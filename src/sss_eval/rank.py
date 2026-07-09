"""Scoring and fusion.

RRF (Cormack et al.) fuses ranked lists without ever comparing their scores.
Fuse.js returns a fuzzy-match distance; the vector index returns a cosine
similarity. Those live on incomparable scales, and min-max normalizing them
would make a document's score depend on which *other* documents matched.
"""

from collections.abc import Sequence

import numpy as np

RRF_K = 60


def cosine_scores(query: np.ndarray, docs: np.ndarray) -> np.ndarray:
    """Cosine similarity of `query` against each row of `docs`."""
    qn = np.linalg.norm(query)
    if qn == 0:
        return np.zeros(len(docs), dtype=np.float32)
    dn = np.linalg.norm(docs, axis=1)
    dn = np.where(dn == 0, 1.0, dn)
    return ((docs @ query) / (dn * qn)).astype(np.float32)


def rollup_to_posts(
    posts: Sequence[str],
    scores: np.ndarray,
    with_index: bool = False,
) -> list[tuple]:
    """Collapse chunk scores to one entry per post, keeping its best chunk.

    Ties (equal best score across posts) break by post id, ascending, so
    output order is deterministic and reproducible across runs.

    The winning score is returned as whatever scalar type `scores` holds
    (np.float32 for the arrays this module works with elsewhere), not cast
    to a plain Python float. Casting float32 -> float64 via `float()` widens
    the value's decimal representation (e.g. float32(0.9) becomes
    0.8999999761581421 as a float64), which then compares unequal to the
    literal 0.9 in tests. Left as np.float32, NumPy 2.x's weak-scalar
    promotion rules compare it against Python float literals at float32
    precision instead, so `np.float32(0.9) == 0.9` is True. Do not "fix"
    this by adding a `float()` cast.
    """
    best: dict[str, tuple] = {}
    for i, (post, score) in enumerate(zip(posts, scores, strict=True)):
        if post not in best or score > best[post][0]:
            best[post] = (score, i)
    ordered = sorted(best.items(), key=lambda kv: (-kv[1][0], kv[0]))
    if with_index:
        return [(p, s, i) for p, (s, i) in ordered]
    return [(p, s) for p, (s, _) in ordered]


def rrf(
    ranked_lists: Sequence[Sequence[str]], k: int = RRF_K
) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion. `ranked_lists` are best-first document ids."""
    scores: dict[str, float] = {}
    for lst in ranked_lists:
        for rank, doc in enumerate(lst, start=1):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
