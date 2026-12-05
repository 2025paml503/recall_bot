"""RRF tests - reproduce the CS4 worked example.

The CS4 worked example
----------------------
Two ranked lists (best first) and ``k = 60``::

    dense = [A, B, C, D, E, F]
    bm25  = [A, B, C, D, F, E]

    RRF(A) = 1/61 + 1/61 = 0.032787
    RRF(B) = 1/62 + 1/62 = 0.032258
    RRF(C) = 1/63 + 1/63 = 0.031746
    RRF(D) = 1/64 + 1/64 = 0.031250
    RRF(E) = 1/65 + 1/66 = 0.030536
    RRF(F) = 1/66 + 1/65 = 0.030536   (tied with E)

Fused order: **A, B, C, D, then E and F tied.**
"""
from __future__ import annotations

import math

from src.rrf import rrf_fuse, rrf_ranking, rrf_score

DENSE = ["A", "B", "C", "D", "E", "F"]
BM25 = ["A", "B", "C", "D", "F", "E"]


def test_rrf_header_scores():
    s = rrf_score([DENSE, BM25], k=60)
    assert math.isclose(s["A"], 2 / 61, rel_tol=1e-9)
    assert math.isclose(s["D"], 2 / 64, rel_tol=1e-9)
    assert math.isclose(s["E"], 1 / 65 + 1 / 66, rel_tol=1e-9)


def test_cs4_ranking_abcd_then_ef_tied():
    order = rrf_ranking([DENSE, BM25], k=60)
    assert order[:4] == ["A", "B", "C", "D"]
    assert set(order[4:]) == {"E", "F"}

    s = rrf_score([DENSE, BM25], k=60)
    assert math.isclose(s["E"], s["F"], rel_tol=1e-12)


def test_rrf_fuse_pairs():
    fused = dict(rrf_fuse([DENSE, BM25], k=60))
    # A is strictly the best, D strictly beats the tied pair.
    assert fused["A"] > fused["B"] > fused["C"] > fused["D"] > fused["E"]


def test_single_list_is_identity():
    assert rrf_ranking([["X", "Y", "Z"]], k=60) == ["X", "Y", "Z"]


def test_k_effect_is_monotone():
    # A larger k flattens the differences but preserves the order.
    assert rrf_ranking([DENSE, BM25], k=1)[:4] == ["A", "B", "C", "D"]
    assert rrf_ranking([DENSE, BM25], k=1000)[:4] == ["A", "B", "C", "D"]
