import pytest

from sss_eval.metrics import mrr_at_k, recall_at_k


def test_recall_is_the_fraction_of_relevant_docs_found_in_the_top_k():
    assert recall_at_k(["a", "b", "c"], {"a", "d"}, k=3) == pytest.approx(0.5)
    assert recall_at_k(["a", "b", "c"], {"a", "b"}, k=3) == pytest.approx(1.0)


def test_recall_respects_the_cutoff():
    assert recall_at_k(["x", "y", "a"], {"a"}, k=2) == pytest.approx(0.0)
    assert recall_at_k(["x", "y", "a"], {"a"}, k=3) == pytest.approx(1.0)


def test_recall_with_no_relevant_docs_is_zero_not_a_crash():
    assert recall_at_k(["a"], set(), k=1) == 0.0


def test_recall_is_capped_below_one_when_more_relevant_docs_exist_than_k():
    # Plain recall@k, not a k-capped variant: only 2 of 3 relevant docs can
    # possibly appear in the top 2, so the max achievable score is 2/3.
    assert recall_at_k(["a", "b"], {"a", "b", "c"}, k=2) == pytest.approx(2 / 3)


def test_recall_does_not_double_count_duplicate_ids_in_the_ranking():
    assert recall_at_k(["a", "a", "a"], {"a", "b"}, k=3) == pytest.approx(0.5)


def test_mrr_uses_the_reciprocal_of_the_first_relevant_rank():
    assert mrr_at_k(["x", "a", "y"], {"a"}, k=10) == pytest.approx(1 / 2)
    assert mrr_at_k(["a"], {"a"}, k=10) == pytest.approx(1.0)


def test_mrr_is_zero_when_nothing_relevant_is_in_the_top_k():
    assert mrr_at_k(["x", "y", "a"], {"a"}, k=2) == 0.0


def test_mrr_of_an_empty_ranking_is_zero():
    assert mrr_at_k([], {"a"}, k=10) == 0.0


def test_recall_and_mrr_with_k_zero_examine_nothing_and_score_zero():
    assert recall_at_k(["a"], {"a"}, k=0) == 0.0
    assert mrr_at_k(["a"], {"a"}, k=0) == 0.0


def test_negative_k_is_an_error_not_a_misleading_slice():
    # ranking[:-1] would silently drop the last item and mislead; reject it.
    with pytest.raises(ValueError, match="non-negative"):
        recall_at_k(["a", "b"], {"a"}, k=-1)
    with pytest.raises(ValueError, match="non-negative"):
        mrr_at_k(["a", "b"], {"a"}, k=-1)
