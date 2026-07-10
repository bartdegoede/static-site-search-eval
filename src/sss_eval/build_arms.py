"""Assemble every benchmark arm into the format `evaluate.py` consumes.

Each arm writes one doc-vector matrix and one query-vector archive, plus a spec
entry naming its measured first-query download cost. Every arm embeds the same
chunks and the same 30 queries; only the model differs.
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from model2vec import StaticModel

from sss_eval.build import load_chunks
from sss_eval.corpus import load_corpus

# ---------------------------------------------------------------------------
# Measured, not estimated. Each constant below was obtained by hand against a
# file that actually exists on disk (or a CDN response) at the time this was
# written; see the Task 16 report for the exact command used for each one.
# ---------------------------------------------------------------------------

# `gzip -c node_modules/@ternlight/base/pkg-node/tern_engine_bg.wasm | wc -c`
TERNLIGHT_BASE_GZIP_WASM_BYTES = 7_186_457

# `gzip -c node_modules/@ternlight/mini/pkg-node/tern_engine_bg.wasm | wc -c`
TERNLIGHT_MINI_GZIP_WASM_BYTES = 5_046_230

# Size on disk of the cached ONNX q8 weights transformers.js downloads for
# Xenova/all-MiniLM-L6-v2 (node/build_minilm.mjs's `dtype: "q8"` pipeline).
# Path (pnpm store): node_modules/.pnpm/@huggingface+transformers@3.8.1/
#   node_modules/@huggingface/transformers/.cache/Xenova/all-MiniLM-L6-v2/
#   onnx/model_quantized.onnx
# `wc -c` on that file == 22972370, which matches the `x-linked-size` header
# HuggingFace's CDN reports for the same file (confirmed via `curl -sI`).
MINILM_ONNX_BYTES = 22_972_370

# Gzipped size of the jsDelivr ESM bundle for @huggingface/transformers@3.8.1,
# fetched once via `curl -s -o build/transformers-esm-bundle.js
# https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1/+esm` and then
# `gzip -c build/transformers-esm-bundle.js | wc -c`.
MINILM_RUNTIME_GZIP_BYTES = 129_786

MINILM_DOWNLOAD_BYTES = MINILM_ONNX_BYTES + MINILM_RUNTIME_GZIP_BYTES

# The chunk configuration the three Node arms (minilm, ternlight-base,
# ternlight-mini) were actually generated at -- see build/*.json's `posts`
# length (179) and node/build_minilm.mjs / node/build_ternlight.mjs, which
# both embed whatever build/chunks.json contains. That file was produced by
# `dump_chunks.py --chunk-size 1000 --chunk-overlap 200` with title_prefix on
# (the default), and never regenerated per-arm.
NODE_ARM_CHUNK_CONFIG = {"chunk_size": 1000, "chunk_overlap": 200, "title_prefix": True}

POTION_MODEL_SWEEP: list[tuple[str, int | None]] = [
    ("minishlab/potion-base-8M", None),
    ("minishlab/potion-base-8M", 128),
    ("minishlab/potion-base-2M", None),
    ("minishlab/potion-retrieval-32M", None),
]
CHUNK_SWEEP: list[tuple[int, int]] = [(600, 120), (1000, 200), (1500, 300)]
TITLE_PREFIX_SWEEP: list[bool] = [True, False]


@dataclass
class ArmSpec:
    name: str
    download_bytes: int


def load_node_vectors(path: Path) -> np.ndarray:
    """Read `{model, dims, posts, vectors, queryVectors}` written by the .mjs arms."""
    payload = json.loads(Path(path).read_text())
    vecs = np.asarray(payload["vectors"], dtype=np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vecs / norms


def whole_post_texts(corpus: Path) -> list[tuple[str, str]]:
    """One (slug, text) per post -- the baseline arm that skips chunking entirely."""
    out = []
    for post in load_corpus(corpus):
        body = "\n\n".join(s.text for s in post.sections)
        out.append((post.slug, f"{post.title}\n\n{post.description}\n\n{body}"))
    return out


def queries(path: Path) -> list[str]:
    return [q["query"] for q in yaml.safe_load(Path(path).read_text())]


def write_arm(spec, *, doc_posts, doc_vectors, query_vectors, outdir) -> dict:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    doc_path = outdir / f"{spec.name}.docs.npy"
    qry_path = outdir / f"{spec.name}.queries.npz"
    np.save(doc_path, np.asarray(doc_vectors, dtype=np.float32))
    np.savez(
        qry_path,
        **{k: np.asarray(v, dtype=np.float32) for k, v in query_vectors.items()},
    )
    return {
        "name": spec.name,
        "download_bytes": spec.download_bytes,
        "doc_posts": doc_posts,
        "doc_vectors": str(doc_path),
        "query_vectors": str(qry_path),
    }


def _token_table_download_bytes(model) -> int:
    """int8 table (vocab x dims) + one fp32 scale per row + the vocab JSON.

    Computed from the SAME id-indexed vocab list `artifacts.py` writes (a
    list indexed by token id), not `sorted(get_vocab())` -- `get_vocab()`
    returns a token->id dict in insertion order, and sorting it alphabetizes
    tokens instead of indexing them by id. The two lists differ, and this
    number is quoted in the blog post, so it has to be the real one.
    """
    vocab_map = model.tokenizer.get_vocab()
    vocab = [""] * len(vocab_map)
    for token, idx in vocab_map.items():
        vocab[idx] = token
    vocab_bytes = len(json.dumps(vocab, ensure_ascii=False).encode("utf-8"))
    d = int(model.embedding.shape[1])
    return int(model.embedding.shape[0] * (d + 4) + vocab_bytes)


def potion_arm(
    corpus: Path,
    queries_path: Path,
    model_id: str,
    dims: int | None,
    chunk_size: int,
    overlap: int,
    title_prefix: bool,
    outdir: Path,
) -> dict:
    model = StaticModel.from_pretrained(model_id, dimensionality=dims)
    d = int(model.embedding.shape[1])
    tp_tag = "tp" if title_prefix else "notp"
    name = f"{model_id.split('/')[-1]}-{d}d-c{chunk_size}-o{overlap}-{tp_tag}"

    chunks = load_chunks(corpus, chunk_size, overlap, title_prefix)
    doc_posts = [c.post for c in chunks]
    doc_vectors = model.encode([c.text for c in chunks])

    qs = queries(queries_path)
    query_vectors = dict(zip(qs, model.encode(qs), strict=True))

    download = _token_table_download_bytes(model)
    spec = ArmSpec(name=name, download_bytes=download)
    entry = write_arm(
        spec,
        doc_posts=doc_posts,
        doc_vectors=doc_vectors,
        query_vectors=query_vectors,
        outdir=outdir,
    )
    entry["model_id"] = model_id
    entry["dims"] = d
    entry["chunk_config"] = {
        "chunk_size": chunk_size,
        "chunk_overlap": overlap,
        "title_prefix": title_prefix,
    }
    entry["swept"] = True
    return entry


def node_arm(
    name: str, json_path: Path, download_bytes: int, queries_path: Path, outdir: Path
) -> dict:
    payload = json.loads(Path(json_path).read_text())
    posts = payload["posts"]
    vectors = load_node_vectors(json_path)
    if len(vectors) != len(posts):
        raise ValueError(
            f"{json_path}: {len(vectors)} vectors but {len(posts)} posts -- "
            "a silent chunk/post mismatch would score every query as a miss"
        )

    want = set(queries(queries_path))
    have = set(payload["queryVectors"])
    if have != want:
        missing = sorted(want - have)
        extra = sorted(have - want)
        raise ValueError(
            f"{json_path}: query set mismatch against {queries_path} "
            f"(missing={missing}, extra={extra})"
        )

    query_vectors = {
        q: np.asarray(v, dtype=np.float32) for q, v in payload["queryVectors"].items()
    }

    spec = ArmSpec(name=name, download_bytes=download_bytes)
    entry = write_arm(
        spec,
        doc_posts=posts,
        doc_vectors=vectors,
        query_vectors=query_vectors,
        outdir=outdir,
    )
    entry["model_id"] = payload["model"]
    entry["dims"] = payload["dims"]
    entry["chunk_config"] = dict(NODE_ARM_CHUNK_CONFIG)
    entry["swept"] = False
    return entry


def whole_post_arm(
    corpus: Path, queries_path: Path, model_id: str, download_bytes: int, outdir: Path
) -> dict:
    model = StaticModel.from_pretrained(model_id)
    pairs = whole_post_texts(corpus)
    doc_posts = [slug for slug, _ in pairs]
    doc_vectors = model.encode([text for _, text in pairs])

    qs = queries(queries_path)
    query_vectors = dict(zip(qs, model.encode(qs), strict=True))

    name = f"whole-post-{model_id.split('/')[-1]}"
    spec = ArmSpec(name=name, download_bytes=download_bytes)
    entry = write_arm(
        spec,
        doc_posts=doc_posts,
        doc_vectors=doc_vectors,
        query_vectors=query_vectors,
        outdir=outdir,
    )
    entry["model_id"] = model_id
    entry["dims"] = int(model.embedding.shape[1])
    entry["chunk_config"] = {
        "chunk_size": None,
        "chunk_overlap": None,
        "title_prefix": None,
    }
    entry["swept"] = False
    return entry


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Assemble every benchmark arm into evaluate.py's input format."
    )
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--queries", type=Path, required=True)
    ap.add_argument("--outdir", type=Path, default=Path("build/arms"))
    ap.add_argument("--manifest", type=Path, default=Path("build/arms.json"))
    a = ap.parse_args()

    node_dir = a.outdir.parent
    arms: list[dict] = []

    for model_id, dims in POTION_MODEL_SWEEP:
        for chunk_size, overlap in CHUNK_SWEEP:
            for title_prefix in TITLE_PREFIX_SWEEP:
                entry = potion_arm(
                    a.corpus,
                    a.queries,
                    model_id,
                    dims,
                    chunk_size,
                    overlap,
                    title_prefix,
                    a.outdir,
                )
                arms.append(entry)
                print(
                    f"built {entry['name']} ({len(entry['doc_posts'])} chunks, {entry['dims']}d)"
                )

    node_specs = [
        ("minilm-384d-c1000-o200-tp", node_dir / "minilm.json", MINILM_DOWNLOAD_BYTES),
        (
            "ternlight-base-384d-c1000-o200-tp",
            node_dir / "ternlight-base.json",
            TERNLIGHT_BASE_GZIP_WASM_BYTES,
        ),
        (
            "ternlight-mini-384d-c1000-o200-tp",
            node_dir / "ternlight-mini.json",
            TERNLIGHT_MINI_GZIP_WASM_BYTES,
        ),
    ]
    for name, json_path, download_bytes in node_specs:
        entry = node_arm(name, json_path, download_bytes, a.queries, a.outdir)
        arms.append(entry)
        print(
            f"built {entry['name']} ({len(entry['doc_posts'])} vectors, {entry['dims']}d)"
        )

    whole_post_model_id, _ = POTION_MODEL_SWEEP[
        0
    ]  # minishlab/potion-base-8M, full dims
    # Same token table as the full-dims potion-base-8M arms above, so the same
    # download_bytes -- reuse the value already computed during the sweep
    # (the largest dims among that model's arms is the untruncated one)
    # instead of loading the model a second time.
    matching_dims = max(e["dims"] for e in arms if e["model_id"] == whole_post_model_id)
    whole_post_download = next(
        e["download_bytes"]
        for e in arms
        if e["model_id"] == whole_post_model_id and e["dims"] == matching_dims
    )
    entry = whole_post_arm(
        a.corpus, a.queries, whole_post_model_id, whole_post_download, a.outdir
    )
    arms.append(entry)
    print(
        f"built {entry['name']} ({len(entry['doc_posts'])} posts, {entry['dims']}d) -- EXPECTED TO FAIL"
    )

    a.manifest.parent.mkdir(parents=True, exist_ok=True)
    a.manifest.write_text(json.dumps({"arms": arms}, indent=2, sort_keys=True) + "\n")
    print(f"{len(arms)} arms -> {a.manifest}")


if __name__ == "__main__":
    main()
