import numpy as np
import pytest

from sss_eval.quantize import dequantize_rows, quantize_rows, quantize_unit


def _cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def test_roundtrip_dtypes_and_shapes():
    rng = np.random.default_rng(0)
    mat = rng.normal(size=(500, 256)).astype(np.float32)
    q, scales = quantize_rows(mat)
    assert q.dtype == np.int8 and q.shape == mat.shape
    assert scales.dtype == np.float32 and scales.shape == (500,)
    assert dequantize_rows(q, scales).shape == mat.shape


def test_per_row_scales_preserve_wildly_different_row_magnitudes():
    mat = np.stack(
        [
            np.full(64, 0.001, dtype=np.float32),
            np.full(64, 100.0, dtype=np.float32),
        ]
    )
    out = dequantize_rows(*quantize_rows(mat))
    assert np.linalg.norm(out[0]) == pytest.approx(np.linalg.norm(mat[0]), rel=0.02)
    assert np.linalg.norm(out[1]) == pytest.approx(np.linalg.norm(mat[1]), rel=0.02)


def test_roundtrip_cosine_fidelity_is_at_least_0_999():
    rng = np.random.default_rng(1)
    mat = rng.normal(size=(2000, 256)).astype(np.float32)
    out = dequantize_rows(*quantize_rows(mat))
    assert min(_cos(mat[i], out[i]) for i in range(0, 2000, 7)) >= 0.999


def test_mean_pooled_query_vector_survives_quantization():
    """The property that actually matters: quantize the table, gather + mean +
    normalize, and compare against the same operation in fp32."""
    rng = np.random.default_rng(2)
    table = rng.normal(size=(30000, 256)).astype(np.float32)
    table *= rng.lognormal(0, 1.5, size=(30000, 1)).astype(
        np.float32
    )  # zipf-ish magnitudes
    q, scales = quantize_rows(table)
    approx = dequantize_rows(q, scales)

    for _ in range(50):
        ids = rng.integers(0, 30000, size=rng.integers(1, 40))
        exact = table[ids].mean(axis=0)
        got = approx[ids].mean(axis=0)
        assert _cos(exact, got) >= 0.999


def test_all_zero_rows_do_not_divide_by_zero():
    mat = np.zeros((3, 8), dtype=np.float32)
    q, scales = quantize_rows(mat)
    assert np.all(q == 0) and np.all(np.isfinite(scales))


def test_quantize_unit_uses_a_single_global_scale_for_normalized_vectors():
    rng = np.random.default_rng(3)
    vecs = rng.normal(size=(100, 128)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    q = quantize_unit(vecs)
    assert q.dtype == np.int8
    back = q.astype(np.float32) / 127.0
    assert min(_cos(vecs[i], back[i]) for i in range(100)) >= 0.999


def test_quantize_unit_rejects_non_normalized_input():
    rng = np.random.default_rng(4)
    vecs = rng.normal(size=(10, 32)).astype(np.float32)
    vecs *= 5.0  # norm ~= 5, not 1 -- would silently clip and corrupt if unchecked
    with pytest.raises(ValueError):
        quantize_unit(vecs)
