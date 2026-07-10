"""Score every arm, fuse with the Fuse.js baseline, apply the pre-registered rule.

Thirty queries is a small sample. Report per-family counts; a 0.01 difference in
overall recall is noise. precision@3 is reported because recall@3 alone rewards an
engine that returns the whole corpus.
"""

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from sss_eval.metrics import mrr_at_k, precision_at_k, recall_at_k
from sss_eval.rank import cosine_scores, rollup_to_posts, rrf

RECALL_TOLERANCE = 0.03

FAMILIES = ("exact", "conceptual", "navigational")


@dataclass
class ArmResult:
    name: str
    download_bytes: int
    recall_at_3: float
    mrr_at_10: float
    precision_at_3: float
    per_family: dict[str, dict[str, float]] = field(default_factory=dict)
    swept: bool = True
    kind: str = "semantic"


def select_winner(arms: list[ArmResult]) -> ArmResult:
    """Smallest download within RECALL_TOLERANCE of the best recall@3; MRR breaks ties."""
    if not arms:
        raise ValueError("no arms to select from")
    best = max(a.recall_at_3 for a in arms)
    eligible = [a for a in arms if a.recall_at_3 >= best - RECALL_TOLERANCE]
    return min(eligible, key=lambda a: (a.download_bytes, -a.mrr_at_10))


def _rank_for_query(
    query: str,
    doc_posts: Sequence[str],
    doc_vectors: np.ndarray,
    query_vectors: dict[str, np.ndarray],
    keyword_ranks: dict[str, list[str]] | None,
) -> list[str]:
    """Semantic ranking for one query, optionally fused with the keyword baseline.

    Raises KeyError if `query` is missing from `query_vectors` -- silently
    scoring a missing query as a miss would understate the arm and hide a
    build bug.
    """
    qvec = query_vectors[query]
    scores = cosine_scores(qvec, doc_vectors)
    semantic_ranking = [post for post, _ in rollup_to_posts(doc_posts, scores)]
    if keyword_ranks is not None:
        fused = rrf([keyword_ranks.get(query, []), semantic_ranking])
        return [doc for doc, _ in fused]
    return semantic_ranking


def score_arm(
    name: str,
    download_bytes: int,
    doc_posts: Sequence[str],
    doc_vectors: np.ndarray,
    query_vectors: dict[str, np.ndarray],
    queries: list[dict],
    keyword_ranks: dict[str, list[str]] | None = None,
    swept: bool = True,
) -> ArmResult:
    """Score one arm over every query, semantic-only or fused with a keyword baseline.

    Query vectors and doc vectors are float32. Accumulates recall@3, MRR@10,
    and precision@3 overall and per family, as an arithmetic mean over queries.
    """
    kind = "hybrid" if keyword_ranks is not None else "semantic"

    overall_recall, overall_mrr, overall_prec = [], [], []
    per_family: dict[str, dict[str, list[float]]] = {
        fam: {"recall_at_3": [], "mrr_at_10": [], "precision_at_3": []}
        for fam in FAMILIES
    }

    for q in queries:
        query, family, relevant = q["query"], q["family"], set(q["relevant"])
        ranking = _rank_for_query(
            query, doc_posts, doc_vectors, query_vectors, keyword_ranks
        )

        recall3 = recall_at_k(ranking, relevant, 3)
        mrr10 = mrr_at_k(ranking, relevant, 10)
        prec3 = precision_at_k(ranking, relevant, 3)

        overall_recall.append(recall3)
        overall_mrr.append(mrr10)
        overall_prec.append(prec3)

        per_family[family]["recall_at_3"].append(recall3)
        per_family[family]["mrr_at_10"].append(mrr10)
        per_family[family]["precision_at_3"].append(prec3)

    per_family_means = {
        fam: {
            metric: sum(vals) / len(vals) if vals else 0.0
            for metric, vals in metrics.items()
        }
        for fam, metrics in per_family.items()
    }

    return ArmResult(
        name=name,
        download_bytes=download_bytes,
        recall_at_3=sum(overall_recall) / len(overall_recall),
        mrr_at_10=sum(overall_mrr) / len(overall_mrr),
        precision_at_3=sum(overall_prec) / len(overall_prec),
        per_family=per_family_means,
        swept=swept,
        kind=kind,
    )


def score_keyword_baseline(
    keyword_ranks: dict[str, list[str]], queries: list[dict]
) -> ArmResult:
    """Score the Fuse.js baseline alone, with no vectors involved.

    download_bytes is 0 -- it ships with the site already and downloads
    nothing extra -- which is exactly why it must be excluded from the
    semantic ship rule (see main()).
    """
    overall_recall, overall_mrr, overall_prec = [], [], []
    per_family: dict[str, dict[str, list[float]]] = {
        fam: {"recall_at_3": [], "mrr_at_10": [], "precision_at_3": []}
        for fam in FAMILIES
    }

    for q in queries:
        query, family, relevant = q["query"], q["family"], set(q["relevant"])
        ranking = keyword_ranks.get(query, [])

        recall3 = recall_at_k(ranking, relevant, 3)
        mrr10 = mrr_at_k(ranking, relevant, 10)
        prec3 = precision_at_k(ranking, relevant, 3)

        overall_recall.append(recall3)
        overall_mrr.append(mrr10)
        overall_prec.append(prec3)

        per_family[family]["recall_at_3"].append(recall3)
        per_family[family]["mrr_at_10"].append(mrr10)
        per_family[family]["precision_at_3"].append(prec3)

    per_family_means = {
        fam: {
            metric: sum(vals) / len(vals) if vals else 0.0
            for metric, vals in metrics.items()
        }
        for fam, metrics in per_family.items()
    }

    return ArmResult(
        name="keyword",
        download_bytes=0,
        recall_at_3=sum(overall_recall) / len(overall_recall),
        mrr_at_10=sum(overall_mrr) / len(overall_mrr),
        precision_at_3=sum(overall_prec) / len(overall_prec),
        per_family=per_family_means,
        swept=True,
        kind="keyword",
    )


def _load_queries(path: Path) -> list[dict]:
    return yaml.safe_load(path.read_text())


def _load_arms(path: Path) -> list[dict]:
    return json.loads(path.read_text())["arms"]


def _load_keyword_ranks(path: Path) -> dict[str, list[str]]:
    return json.loads(path.read_text())


def _format_row(result: ArmResult, is_winner: bool) -> list[str]:
    marker = "*" if is_winner else ""
    dagger = "†" if not result.swept else ""
    name = f"{result.name}{dagger}{marker}"
    # Decimal MB (10^6), matching how download sizes are conventionally quoted.
    # This column used to divide by 1024**2 while still saying "MB", which
    # understated every arm by 4.8%.
    mb = result.download_bytes / 1e6
    row = [
        name,
        f"{mb:.2f}",
        f"{result.recall_at_3:.3f}",
        f"{result.mrr_at_10:.3f}",
        f"{result.precision_at_3:.3f}",
    ]
    for fam in FAMILIES:
        row.append(f"{result.per_family.get(fam, {}).get('recall_at_3', 0.0):.3f}")
    return row


def print_table(results: list[ArmResult], winner: ArmResult) -> None:
    headers = ["arm", "MB", "recall@3", "mrr@10", "prec@3"] + [
        f"{f}@3" for f in FAMILIES
    ]
    rows = [
        _format_row(r, is_winner=(r.name == winner.name and r.kind != "keyword"))
        for r in sorted(results, key=lambda r: -r.recall_at_3)
    ]
    widths = [
        max(len(h), *(len(row[i]) for row in rows)) for i, h in enumerate(headers)
    ]
    header_line = "  ".join(h.ljust(w) for h, w in zip(headers, widths, strict=True))
    print(header_line)
    print("  ".join("-" * w for w in widths))
    for row in rows:
        print("  ".join(c.ljust(w) for c, w in zip(row, widths, strict=True)))
    if any(not r.swept for r in results):
        print(
            "\n† not part of the chunk/dims/title-prefix sweep -- built once at "
            "chunk_size=1000, chunk_overlap=200, title_prefix=true only."
        )


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Score every arm against the 30-query eval set."
    )
    ap.add_argument(
        "--queries", type=Path, default=Path("examples/degoe-de/queries.yaml")
    )
    ap.add_argument("--arms", type=Path, default=Path("build/arms.json"))
    ap.add_argument("--keyword-ranks", type=Path, default=Path("build/fuse-ranks.json"))
    ap.add_argument(
        "--json", type=Path, default=None, help="optional path to dump all results"
    )
    args = ap.parse_args()

    queries = _load_queries(args.queries)
    arm_specs = _load_arms(args.arms)
    keyword_ranks = _load_keyword_ranks(args.keyword_ranks)

    all_results: list[ArmResult] = []

    # Row 1: the Fuse.js keyword baseline alone. Must appear in the table but
    # is excluded from the ship rule below (download_bytes=0 would trivially win
    # a rule about the smallest semantic download).
    keyword_result = score_keyword_baseline(keyword_ranks, queries)
    all_results.append(keyword_result)

    # Rows 2 and 3: every arm, semantic-only and +rrf hybrid with the keyword
    # baseline. These are the only rows eligible for select_winner.
    ship_rule_candidates: list[ArmResult] = []
    for spec in arm_specs:
        doc_posts = spec["doc_posts"]
        doc_vectors = np.load(spec["doc_vectors"])
        query_vectors_npz = np.load(spec["query_vectors"])
        query_vectors = {k: query_vectors_npz[k] for k in query_vectors_npz.files}

        semantic = score_arm(
            spec["name"],
            spec["download_bytes"],
            doc_posts,
            doc_vectors,
            query_vectors,
            queries,
            keyword_ranks=None,
            swept=spec["swept"],
        )
        all_results.append(semantic)
        ship_rule_candidates.append(semantic)

        hybrid = score_arm(
            f"{spec['name']}+rrf",
            spec["download_bytes"],
            doc_posts,
            doc_vectors,
            query_vectors,
            queries,
            keyword_ranks=keyword_ranks,
            swept=spec["swept"],
        )
        all_results.append(hybrid)
        ship_rule_candidates.append(hybrid)

    winner = select_winner(ship_rule_candidates)

    print_table(all_results, winner)
    print(f"\nwinner (ship rule, tolerance {RECALL_TOLERANCE}): {winner.name}")

    if args.json:
        payload = {
            "winner": winner.name,
            "tolerance": RECALL_TOLERANCE,
            "results": [
                {
                    "name": r.name,
                    "kind": r.kind,
                    "download_bytes": r.download_bytes,
                    "recall_at_3": r.recall_at_3,
                    "mrr_at_10": r.mrr_at_10,
                    "precision_at_3": r.precision_at_3,
                    "per_family": r.per_family,
                    "swept": r.swept,
                }
                for r in all_results
            ],
        }
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
