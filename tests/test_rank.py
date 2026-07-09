import numpy as np

from sss_eval.rank import cosine_scores, rollup_to_posts, rrf


def test_cosine_scores_of_identical_unit_vectors_is_one():
    q = np.array([1.0, 0.0], dtype=np.float32)
    docs = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    np.testing.assert_allclose(cosine_scores(q, docs), [1.0, 0.0], atol=1e-6)


def test_cosine_scores_normalizes_unnormalized_inputs():
    q = np.array([3.0, 0.0], dtype=np.float32)
    docs = np.array([[7.0, 0.0]], dtype=np.float32)
    np.testing.assert_allclose(cosine_scores(q, docs), [1.0], atol=1e-6)


def test_cosine_scores_of_a_zero_query_is_all_zeros():
    q = np.zeros(2, dtype=np.float32)
    docs = np.array([[1.0, 0.0]], dtype=np.float32)
    np.testing.assert_allclose(cosine_scores(q, docs), [0.0])


def test_cosine_scores_of_a_zero_doc_row_is_zero_not_nan():
    q = np.array([1.0, 0.0], dtype=np.float32)
    docs = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float32)
    result = cosine_scores(q, docs)
    assert not np.isnan(result).any()
    np.testing.assert_allclose(result, [0.0, 1.0], atol=1e-6)


def test_cosine_scores_does_not_mutate_docs():
    q = np.array([1.0, 0.0], dtype=np.float32)
    docs = np.array([[0.0, 0.0], [3.0, 4.0]], dtype=np.float32)
    docs_copy = docs.copy()
    cosine_scores(q, docs)
    np.testing.assert_array_equal(docs, docs_copy)


def test_rollup_takes_the_best_chunk_per_post_and_sorts_descending():
    posts = ["a", "b", "a", "b"]
    scores = np.array([0.1, 0.9, 0.7, 0.2], dtype=np.float32)
    assert rollup_to_posts(posts, scores) == [("b", 0.9), ("a", 0.7)]


def test_rollup_records_the_winning_chunk_index_when_asked():
    posts = ["a", "a"]
    scores = np.array([0.1, 0.7], dtype=np.float32)
    assert rollup_to_posts(posts, scores, with_index=True) == [("a", 0.7, 1)]


def test_rollup_tie_breaks_by_post_id_for_reproducibility():
    posts = ["z", "a"]
    scores = np.array([0.5, 0.5], dtype=np.float32)
    assert rollup_to_posts(posts, scores) == [("a", 0.5), ("z", 0.5)]


def test_rrf_a_doc_ranked_third_by_both_beats_a_doc_ranked_first_by_one():
    fused = rrf([["x", "p", "q"], ["y", "r", "q"]], k=60)
    assert fused[0][0] == "q"
    assert abs(fused[0][1] - (1 / 63 + 1 / 63)) < 1e-12


def test_rrf_single_engine_preserves_that_engines_order():
    assert [d for d, _ in rrf([["a", "b", "c"]], k=60)] == ["a", "b", "c"]


def test_rrf_ignores_documents_absent_from_a_list_rather_than_penalizing_them():
    fused = dict(rrf([["a"], ["b"]], k=60))
    assert fused["a"] == fused["b"] == 1 / 61


def test_rrf_with_no_engines_returns_empty():
    assert rrf([], k=60) == []


def test_rrf_ties_break_lexicographically_by_doc_id():
    fused = rrf([["a"], ["b"]], k=60)
    assert fused == [("a", 1 / 61), ("b", 1 / 61)]


def test_rrf_of_one_engine_with_an_empty_list_is_empty():
    assert rrf([[]]) == []
