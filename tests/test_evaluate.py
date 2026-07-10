import numpy as np
import pytest

from sss_eval.evaluate import ArmResult, score_arm, select_winner


def _arm(name, download_bytes, recall3, mrr10):
    return ArmResult(
        name=name,
        download_bytes=download_bytes,
        recall_at_3=recall3,
        mrr_at_10=mrr10,
        precision_at_3=0.0,
        per_family={},
    )


def test_picks_the_smallest_arm_within_the_tolerance_of_the_best_recall():
    arms = [
        _arm("minilm", 23_100_000, 0.87, 0.80),
        _arm("potion-8m", 7_990_000, 0.85, 0.78),
        _arm("potion-2m", 2_320_000, 0.70, 0.60),
    ]
    assert select_winner(arms).name == "potion-8m"


def test_a_much_smaller_arm_outside_the_tolerance_does_not_win():
    arms = [
        _arm("minilm", 23_100_000, 0.87, 0.80),
        _arm("potion-2m", 2_320_000, 0.83, 0.79),  # 0.04 behind, outside 0.03
    ]
    assert select_winner(arms).name == "minilm"


def test_ties_on_download_size_are_broken_by_mrr():
    arms = [_arm("a", 1_000_000, 0.80, 0.70), _arm("b", 1_000_000, 0.80, 0.75)]
    assert select_winner(arms).name == "b"


def test_the_best_arm_wins_when_it_is_also_the_smallest():
    arms = [_arm("a", 100, 0.9, 0.9), _arm("b", 200, 0.5, 0.5)]
    assert select_winner(arms).name == "a"


def test_an_arm_exactly_at_the_tolerance_boundary_is_eligible():
    """0.03 behind is within tolerance; 0.0301 is not. Pin the boundary."""
    arms = [_arm("big", 10_000_000, 0.90, 0.9), _arm("small", 1_000_000, 0.87, 0.5)]
    assert select_winner(arms).name == "small"


def test_no_arms_is_an_error_rather_than_a_silent_none():
    with pytest.raises(ValueError):
        select_winner([])


# --- score_arm -----------------------------------------------------------
#
# Two posts ("a", "b"), four chunks (two per post). The query vector points
# directly at "b"'s second chunk, so semantic-only ranking should put "b"
# first for every query -- recall@3 == 1.0 when "b" is the relevant post.


def _tiny_vectors():
    doc_posts = ["a", "a", "b", "b"]
    doc_vectors = np.array(
        [
            [1.0, 0.0],  # a, chunk 0
            [0.9, 0.1],  # a, chunk 1
            [0.0, 1.0],  # b, chunk 0
            [-0.1, 1.0],  # b, chunk 1 (best match for the query below)
        ],
        dtype=np.float32,
    )
    query_vectors = {"find b": np.array([-0.1, 1.0], dtype=np.float32)}
    return doc_posts, doc_vectors, query_vectors


def test_score_arm_recall_at_3_is_one_when_the_matching_post_is_relevant():
    doc_posts, doc_vectors, query_vectors = _tiny_vectors()
    queries = [{"query": "find b", "family": "conceptual", "relevant": ["b"]}]
    result = score_arm(
        "tiny",
        100,
        doc_posts,
        doc_vectors,
        query_vectors,
        queries,
    )
    assert result.recall_at_3 == 1.0


def test_score_arm_with_keyword_ranks_changes_the_result():
    doc_posts, doc_vectors, query_vectors = _tiny_vectors()
    # With only two posts, both always land in the top 3, so recall@3 can't
    # distinguish fused from unfused rankings here -- use MRR, which does
    # care about order. Semantically "b" ranks first (the query vector
    # matches it directly), putting the relevant post "a" at rank 2
    # (mrr@10 == 0.5). The keyword baseline is confident "a" is correct; if
    # RRF is actually fusing, that should be enough to pull "a" into rank 1
    # (mrr@10 == 1.0).
    queries = [{"query": "find b", "family": "conceptual", "relevant": ["a"]}]

    semantic_only = score_arm(
        "tiny",
        100,
        doc_posts,
        doc_vectors,
        query_vectors,
        queries,
    )
    hybrid = score_arm(
        "tiny",
        100,
        doc_posts,
        doc_vectors,
        query_vectors,
        queries,
        keyword_ranks={"find b": ["a"]},
    )
    assert semantic_only.mrr_at_10 == pytest.approx(0.5)
    assert hybrid.mrr_at_10 == pytest.approx(1.0)


def test_score_arm_raises_when_a_query_is_missing_from_query_vectors():
    doc_posts, doc_vectors, query_vectors = _tiny_vectors()
    queries = [{"query": "not present", "family": "conceptual", "relevant": ["a"]}]
    with pytest.raises(KeyError):
        score_arm(
            "tiny",
            100,
            doc_posts,
            doc_vectors,
            query_vectors,
            queries,
        )
