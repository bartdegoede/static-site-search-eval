"""Retrieval metrics. Thirty queries is a small sample -- report per-family
counts and do not read meaning into a 0.01 difference.

Both metrics are the plain, uncapped @k variants: `recall_at_k` is the
fraction of *all* relevant docs found in the top k, so it caps below 1.0
whenever more relevant docs exist than k (e.g. 3 relevant docs, k=2 tops
out at 2/3) -- it does not restrict the relevant set to size k first.
"""

from collections.abc import Sequence


def recall_at_k(ranking: Sequence[str], relevant: set[str], k: int) -> float:
    """Fraction of relevant documents appearing in the top k.

    Duplicate ids within the top k are deduplicated before intersecting,
    so a document repeated in `ranking` cannot inflate the score.
    """
    if k < 0:
        raise ValueError(f"k must be non-negative, got {k}")
    if not relevant:
        return 0.0
    return len(set(ranking[:k]) & relevant) / len(relevant)


def mrr_at_k(ranking: Sequence[str], relevant: set[str], k: int) -> float:
    """Reciprocal rank of the first relevant document within the top k."""
    if k < 0:
        raise ValueError(f"k must be non-negative, got {k}")
    for rank, doc in enumerate(ranking[:k], start=1):
        if doc in relevant:
            return 1.0 / rank
    return 0.0


def precision_at_k(ranking: Sequence[str], relevant: set[str], k: int) -> float:
    """Fraction of the top k results that are relevant.

    Guards against a degenerate high-recall config: an engine that returns the
    whole corpus scores well on recall@k and terribly here. Denominator is
    min(k, len(ranking)) so a short ranking is not punished for being short;
    an empty ranking scores 0.0.

    Duplicate ids within the top k are deduplicated before intersecting,
    matching `recall_at_k`'s dedupe semantics: a document repeated in
    `ranking` cannot inflate the score, and it is also not counted twice
    against the denominator (`["a", "a", "b"]` at k=3 has 2 distinct results,
    1 relevant -> 1/2, not 1/3).
    """
    if k < 0:
        raise ValueError(f"k must be non-negative, got {k}")
    top_k = set(ranking[:k])
    if not top_k:
        return 0.0
    return len(top_k & relevant) / len(top_k)
