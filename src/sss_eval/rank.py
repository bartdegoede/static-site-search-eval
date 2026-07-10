"""Scoring and fusion.

RRF (Cormack et al.) fuses ranked lists without ever comparing their scores.
Fuse.js returns a fuzzy-match distance; the vector index returns a cosine
similarity. Those live on incomparable scales, and min-max normalizing them
would make a document's score depend on which *other* documents matched.
"""

from collections.abc import Sequence

import numpy as np

RRF_K = 60


def cosine_scores(query: np.ndarray, docs: np.ndarray) -> np.ndarray:
    """Cosine similarity of `query` against each row of `docs`.

    `docs` may be int8 (the on-disk quantized form): cosine similarity is
    scale-invariant per row, so the global 127 quantization scale cancels and
    int8 docs score identically to their dequantized float32 form -- the
    browser never has to dequantize the document matrix. The query, however,
    must be floating point; an int8 query would make numpy evaluate
    `int8 @ int8` in int8 arithmetic, which wraps around silently.
    """
    if not np.issubdtype(np.asarray(query).dtype, np.floating):
        raise TypeError(
            f"query must be floating point, got {np.asarray(query).dtype}. "
            "int8 @ int8 wraps around silently; dequantize the query first."
        )
    qn = np.linalg.norm(query)
    if qn == 0:
        return np.zeros(len(docs), dtype=np.float32)
    dn = np.linalg.norm(docs, axis=1)
    dn = np.where(dn == 0, 1.0, dn)
    return ((docs @ query) / (dn * qn)).astype(np.float32)


def rollup_to_posts(
    posts: Sequence[str],
    scores: np.ndarray,
    with_index: bool = False,
) -> list[tuple]:
    """Collapse chunk scores to one entry per post, keeping its best chunk.

    Ties (equal best score across posts) break by post id, ascending, so
    output order is deterministic and reproducible across runs.

    The winning score is returned as a plain Python `float`, never np.float32,
    so downstream consumers (JSON writers, `evaluate.py`) can serialize it
    directly -- np.float32 is not JSON-serializable.
    """
    best: dict[str, tuple[float, int]] = {}
    for i, (post, score) in enumerate(zip(posts, scores, strict=True)):
        if post not in best or score > best[post][0]:
            best[post] = (float(score), i)
    ordered = sorted(best.items(), key=lambda kv: (-kv[1][0], kv[0]))
    if with_index:
        return [(p, s, i) for p, (s, i) in ordered]
    return [(p, s) for p, (s, _) in ordered]


def rrf(
    ranked_lists: Sequence[Sequence[str]], k: int = RRF_K
) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion. `ranked_lists` are best-first document ids."""
    scores: dict[str, float] = {}
    for lst in ranked_lists:
        for rank, doc in enumerate(lst, start=1):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
