"""Embed a corpus with a model2vec/potion static model and write artifacts.

This is the function the blog's live pipeline calls. The corpus directory is an
argument; this package knows nothing about any particular site.
"""

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
from model2vec import StaticModel

from sss_eval import __version__
from sss_eval.artifacts import ArtifactSet, write_artifacts
from sss_eval.cache import EmbeddingCache
from sss_eval.chunk import CHUNKER_VERSION, chunk_post
from sss_eval.corpus import load_corpus
from sss_eval.quantize import quantize_rows, quantize_unit


def load_chunks(corpus: Path, chunk_size: int, chunk_overlap: int, title_prefix: bool):
    chunks = []
    for post in load_corpus(corpus):
        chunks.extend(
            chunk_post(
                post, size=chunk_size, overlap=chunk_overlap, title_prefix=title_prefix
            )
        )
    return chunks


def build(
    *,
    corpus: Path,
    model_id: str,
    outdir: Path,
    cache_root: Path = Path(".embed-cache"),
    dims: int | None = None,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    title_prefix: bool = True,
) -> dict:
    model = StaticModel.from_pretrained(model_id, dimensionality=dims)
    dims = int(model.embedding.shape[1])

    chunks = load_chunks(corpus, chunk_size, chunk_overlap, title_prefix)
    cache = EmbeddingCache(
        cache_root,
        model_id=f"{model_id}@{dims}",
        dims=dims,
        chunker_version=CHUNKER_VERSION,
    )
    doc_vectors = cache.embed_many(
        [c.text for c in chunks], lambda ts: model.encode(list(ts))
    )

    token_table, token_scales = quantize_rows(
        np.asarray(model.embedding, dtype=np.float32)
    )

    vocab_map = model.tokenizer.get_vocab()
    vocab = [""] * len(vocab_map)
    for token, idx in vocab_map.items():
        vocab[idx] = token

    art = ArtifactSet(
        model_id=model_id,
        dims=dims,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        title_prefix=title_prefix,
        chunker_version=CHUNKER_VERSION,
        sss_eval_version=__version__,
        chunks=[{k: v for k, v in asdict(c).items() if k != "text"} for c in chunks],
        doc_vectors=quantize_unit(doc_vectors),
        token_table=token_table,
        token_scales=token_scales,
        vocab=vocab,
    )
    return write_artifacts(art, outdir)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Embed a corpus with a potion static model."
    )
    ap.add_argument(
        "--corpus", type=Path, required=True, help="directory of markdown posts"
    )
    ap.add_argument("--outdir", type=Path, required=True)
    ap.add_argument("--model", default="minishlab/potion-base-8M")
    ap.add_argument("--dims", type=int, default=None, help="truncate PCA components")
    ap.add_argument("--chunk-size", type=int, default=1000)
    ap.add_argument("--chunk-overlap", type=int, default=200)
    ap.add_argument("--no-title-prefix", action="store_true")
    a = ap.parse_args()

    manifest = build(
        corpus=a.corpus,
        model_id=a.model,
        outdir=a.outdir,
        dims=a.dims,
        chunk_size=a.chunk_size,
        chunk_overlap=a.chunk_overlap,
        title_prefix=not a.no_title_prefix,
    )
    print(
        f"{manifest['n_chunks']} chunks, {manifest['dims']}d, "
        f"vocab {manifest['vocab_size']} -> {a.outdir}"
    )


if __name__ == "__main__":
    main()
