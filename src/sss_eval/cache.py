"""Content-hash cache so we only re-embed chunks whose text actually changed."""

import hashlib
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np


class EmbeddingCache:
    def __init__(
        self, root: Path, *, model_id: str, dims: int, chunker_version: str
    ) -> None:
        self._prefix = f"{model_id}|{dims}|{chunker_version}|"
        self._dims = dims
        self._dir = Path(root) / hashlib.sha256(self._prefix.encode()).hexdigest()[:16]
        self._dir.mkdir(parents=True, exist_ok=True)

    def _path(self, text: str) -> Path:
        key = hashlib.sha256((self._prefix + text).encode("utf-8")).hexdigest()
        return self._dir / f"{key}.npy"

    def get(self, text: str) -> np.ndarray | None:
        p = self._path(text)
        return np.load(p) if p.exists() else None

    def put(self, text: str, vec: np.ndarray) -> None:
        np.save(self._path(text), np.asarray(vec, dtype=np.float32))

    def embed_many(
        self,
        texts: Sequence[str],
        encoder: Callable[[Sequence[str]], np.ndarray],
    ) -> np.ndarray:
        """Return one row per text, encoding only cache misses."""
        if not texts:
            return np.zeros((0, self._dims), dtype=np.float32)

        cached = {t: self.get(t) for t in dict.fromkeys(texts)}
        misses = [t for t, v in cached.items() if v is None]
        if misses:
            fresh = np.asarray(encoder(misses))
            if len(fresh) != len(misses):
                raise ValueError(
                    f"encoder returned {len(fresh)} rows for {len(misses)} texts"
                )
            for t, vec in zip(misses, fresh, strict=True):
                self.put(t, vec)
                cached[t] = np.asarray(vec, dtype=np.float32)
        return np.stack([cached[t] for t in texts])
