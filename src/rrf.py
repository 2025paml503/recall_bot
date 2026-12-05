"""Reciprocal Rank Fusion - written from scratch (CS4).

    RRF(d) = Σ_r  1 / (k + rank_r(d))

where ``rank_r(d)`` is the 1-based rank of document ``d`` in ranked list
``r`` and ``k`` is the RRF constant (60 in the CS4 example).  Documents that
do not appear in a list contribute nothing from that list.
"""
from __future__ import annotations

from collections import defaultdict


def rrf_score(rank_lists, k: int = 60, weights=None) -> dict:
    """Return a mapping ``doc_id -> fused score``.

    Parameters
    ----------
    rank_lists : list of lists
        Each inner list is a ranked list of doc ids, best first.
    k : int
        The RRF constant.
    weights : list of float, optional
        Per-list weights (default all 1.0).
    """
    if weights is None:
        weights = [1.0] * len(rank_lists)
    scores: dict = defaultdict(float)
    for w, ranks in zip(weights, rank_lists):
        for pos, doc in enumerate(ranks, start=1):
            scores[doc] += w * (1.0 / (k + pos))
    return dict(scores)


def rrf_fuse(rank_lists, k: int = 60, weights=None) -> list[tuple]:
    """Return ``[(doc_id, score), ...]`` sorted best-first (ties: doc id)."""
    scores = rrf_score(rank_lists, k=k, weights=weights)
    return sorted(scores.items(), key=lambda kv: (-kv[1], str(kv[0])))


def rrf_ranking(rank_lists, k: int = 60, weights=None) -> list:
    """Return just the fused order (doc ids)."""
    return [d for d, _ in rrf_fuse(rank_lists, k=k, weights=weights)]
