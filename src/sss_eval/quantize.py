"""int8 quantization.

Token tables use a PER-ROW scale. model2vec mean-pools unnormalized token
vectors and normalizes only the result, so a row's magnitude carries its
zipf/SIF weighting -- that is how the model downweights "the" without a
stopword list. A global scale would destroy it.

Document vectors are already L2-normalized, so a single global scale of 127 is
exact enough and saves shipping a scales array.
"""

import numpy as np


def quantize_rows(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-row int8 quantization. Returns (int8 matrix, fp32 scales)."""
    mat = np.ascontiguousarray(mat, dtype=np.float32)
    peak = np.abs(mat).max(axis=1)
    scales = np.where(peak > 0, peak / 127.0, 1.0).astype(np.float32)
    q = np.rint(mat / scales[:, None]).clip(-127, 127).astype(np.int8)
    return q, scales


def dequantize_rows(q: np.ndarray, scales: np.ndarray) -> np.ndarray:
    return q.astype(np.float32) * scales[:, None]


def quantize_unit(vecs: np.ndarray) -> np.ndarray:
    """int8-quantize already-L2-normalized vectors with a single global scale.

    Requires each row to have unit L2 norm. A caller that passes unnormalized
    vectors would otherwise get silent clipping at +-127 with no error --
    exactly the kind of corruption that shows up as unexplained retrieval
    quality loss ten steps later, so it's cheaper to fail loudly here.
    """
    vecs = np.ascontiguousarray(vecs, dtype=np.float32)
    norms = np.linalg.norm(vecs, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-3):
        bad = np.argmax(np.abs(norms - 1.0))
        raise ValueError(
            "quantize_unit requires L2-normalized rows (norm ~= 1.0); "
            f"row {bad} has norm {norms[bad]:.6f}"
        )
    return np.rint(vecs * 127.0).clip(-127, 127).astype(np.int8)
