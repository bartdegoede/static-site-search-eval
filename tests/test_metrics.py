import pytest

from sss_eval.metrics import mrr_at_k, precision_at_k, recall_at_k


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
    with pytest.raises(ValueError, match="non-negative"):
        precision_at_k(["a", "b"], {"a"}, k=-1)


def test_precision_is_the_fraction_of_top_k_results_that_are_relevant():
    assert precision_at_k(["a", "b", "c"], {"a"}, k=3) == pytest.approx(1 / 3)


def test_precision_denominator_is_the_number_of_results_not_k():
    # Only 2 results exist, both relevant -- score is 2/2, not 2/3. A short
    # ranking is not punished for being short.
    assert precision_at_k(["a", "b"], {"a", "b"}, k=3) == pytest.approx(1.0)


def test_precision_of_an_empty_ranking_is_zero_not_a_crash():
    assert precision_at_k([], {"a"}, k=3) == 0.0


def test_precision_does_not_double_count_duplicate_ids_in_the_ranking():
    # Dedupe semantics match recall_at_k's `set(ranking[:k])`: "a" is deduped
    # to a single distinct result, so the top 3 slice has 2 distinct results
    # ({"a", "b"}), 1 of them relevant -- 1/2, not 1/3 and not 2/3.
    assert precision_at_k(["a", "a", "b"], {"a"}, k=3) == pytest.approx(0.5)


def test_precision_with_k_zero_examines_nothing_and_scores_zero():
    assert precision_at_k(["a"], {"a"}, k=0) == 0.0
