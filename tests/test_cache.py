import numpy as np

from sss_eval.cache import EmbeddingCache


def test_miss_then_hit(tmp_path):
    cache = EmbeddingCache(
        tmp_path, model_id="potion-base-8M", dims=256, chunker_version="1"
    )
    assert cache.get("hello") is None
    vec = np.arange(256, dtype=np.float32)
    cache.put("hello", vec)
    np.testing.assert_array_equal(cache.get("hello"), vec)


def test_different_text_is_a_different_key(tmp_path):
    cache = EmbeddingCache(tmp_path, model_id="m", dims=4, chunker_version="1")
    cache.put("a", np.ones(4, dtype=np.float32))
    assert cache.get("b") is None


def test_changing_model_dims_or_chunker_version_invalidates(tmp_path):
    base = dict(model_id="m", dims=4, chunker_version="1")
    EmbeddingCache(tmp_path, **base).put("a", np.ones(4, dtype=np.float32))

    assert EmbeddingCache(tmp_path, **{**base, "model_id": "other"}).get("a") is None
    assert EmbeddingCache(tmp_path, **{**base, "dims": 8}).get("a") is None
    assert EmbeddingCache(tmp_path, **{**base, "chunker_version": "2"}).get("a") is None
    assert EmbeddingCache(tmp_path, **base).get("a") is not None


def test_embed_many_only_calls_the_encoder_for_misses(tmp_path):
    cache = EmbeddingCache(tmp_path, model_id="m", dims=4, chunker_version="1")
    calls: list[list[str]] = []

    def encoder(texts):
        calls.append(list(texts))
        return np.stack([np.full(4, len(t), dtype=np.float32) for t in texts])

    out = cache.embed_many(["aa", "bbb"], encoder)
    assert calls == [["aa", "bbb"]]
    np.testing.assert_array_equal(out[0], np.full(4, 2.0))

    out2 = cache.embed_many(["aa", "cccc"], encoder)
    assert calls[-1] == ["cccc"]  # only the miss
    np.testing.assert_array_equal(out2[0], np.full(4, 2.0))
    np.testing.assert_array_equal(out2[1], np.full(4, 4.0))


def test_embed_many_returns_rows_in_input_order(tmp_path):
    cache = EmbeddingCache(tmp_path, model_id="m", dims=1, chunker_version="1")
    cache.put("b", np.array([2.0], dtype=np.float32))
    out = cache.embed_many(["a", "b"], lambda ts: np.array([[1.0]], dtype=np.float32))
    np.testing.assert_array_equal(out, np.array([[1.0], [2.0]], dtype=np.float32))


def test_embed_many_dedupes_repeated_texts_in_one_call(tmp_path):
    cache = EmbeddingCache(tmp_path, model_id="m", dims=4, chunker_version="1")
    calls: list[list[str]] = []

    def encoder(texts):
        calls.append(list(texts))
        return np.stack([np.full(4, len(t), dtype=np.float32) for t in texts])

    out = cache.embed_many(["a", "a", "b"], encoder)
    assert calls == [["a", "b"]]  # "a" encoded once, not twice
    assert len(out) == 3
    np.testing.assert_array_equal(out[0], out[1])
    np.testing.assert_array_equal(out[0], np.full(4, 1.0))
    np.testing.assert_array_equal(out[2], np.full(4, 1.0))


def test_embed_many_empty_input_returns_empty_array(tmp_path):
    cache = EmbeddingCache(tmp_path, model_id="m", dims=4, chunker_version="1")
    calls: list[list[str]] = []

    def encoder(texts):
        calls.append(list(texts))
        return np.zeros((0, 4), dtype=np.float32)

    out = cache.embed_many([], encoder)
    assert calls == []  # encoder should not even be called
    assert out.shape == (0, 4)


def test_embed_many_encoder_row_mismatch_raises(tmp_path):
    cache = EmbeddingCache(tmp_path, model_id="m", dims=4, chunker_version="1")

    def bad_encoder(texts):
        # Returns one fewer row than requested.
        return np.zeros((len(texts) - 1, 4), dtype=np.float32)

    try:
        cache.embed_many(["a", "b"], bad_encoder)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for row/text count mismatch")


def test_path_handles_nul_byte_and_very_long_text(tmp_path):
    cache = EmbeddingCache(tmp_path, model_id="m", dims=4, chunker_version="1")
    nul_text = "before\x00after"
    long_text = "x" * 100_000

    cache.put(nul_text, np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))
    cache.put(long_text, np.array([5.0, 6.0, 7.0, 8.0], dtype=np.float32))

    np.testing.assert_array_equal(
        cache.get(nul_text), np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    )
    np.testing.assert_array_equal(
        cache.get(long_text), np.array([5.0, 6.0, 7.0, 8.0], dtype=np.float32)
    )
