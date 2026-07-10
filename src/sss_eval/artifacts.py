"""The on-disk vector format shared by every arm and read by the browser.

Raw ArrayBuffers, never base64 -- base64 costs +33% on the largest file we ship.
Filenames carry a content hash so `manifest.json` is the only URL that must
never be cached.
"""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class ArtifactSet:
    model_id: str
    dims: int
    chunk_size: int
    chunk_overlap: int
    title_prefix: bool
    chunker_version: str
    sss_eval_version: str
    chunks: list[dict]
    doc_vectors: np.ndarray  # int8 (n_chunks, dims)
    token_table: np.ndarray  # int8 (vocab_size, dims)
    token_scales: np.ndarray  # float32 (vocab_size,)
    vocab: list[str]


def _hashed(stem: str, ext: str, payload: bytes) -> str:
    return f"{stem}.{hashlib.sha256(payload).hexdigest()[:12]}.{ext}"


def write_artifacts(art: ArtifactSet, outdir: Path) -> dict:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    payloads = {
        "chunks": (
            "chunks",
            "json",
            json.dumps(art.chunks, ensure_ascii=False, sort_keys=True).encode("utf-8"),
        ),
        "docs": (
            "docs",
            "bin",
            np.ascontiguousarray(art.doc_vectors, dtype=np.int8).tobytes(),
        ),
        "tokens": (
            "tokens",
            "bin",
            np.ascontiguousarray(art.token_table, dtype=np.int8).tobytes(),
        ),
        "scales": (
            "scales",
            "bin",
            np.ascontiguousarray(art.token_scales, dtype="<f4").tobytes(),
        ),
        "vocab": (
            "vocab",
            "json",
            json.dumps(art.vocab, ensure_ascii=False, sort_keys=True).encode("utf-8"),
        ),
    }

    files: dict[str, str] = {}
    for key, (stem, ext, payload) in payloads.items():
        name = _hashed(stem, ext, payload)
        (outdir / name).write_bytes(payload)
        files[key] = name

    manifest = {
        "model_id": art.model_id,
        "dims": art.dims,
        "vocab_size": len(art.vocab),
        "n_chunks": len(art.chunks),
        "chunk_size": art.chunk_size,
        "chunk_overlap": art.chunk_overlap,
        "title_prefix": art.title_prefix,
        "chunker_version": art.chunker_version,
        "sss_eval_version": art.sss_eval_version,
        "doc_scale": 127.0,
        "files": files,
    }
    (outdir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
