"""BM25 tests - reproduce the CS4 worked example.

The CS4 worked example
----------------------
Corpus of **5** documents (token counts in brackets)::

    D1  "clinic clinic doctor doctor doctor visit morning early"   (8)
    D2  "nurse patient ward medicine fever rest water"            (7)
    D3  "report scan test blood sugar diet exercise"             (7)
    D4  "checkup healthy routine vitamin sleep walk daily"       (7)
    D5  "billing invoice payment receipt cash card total"        (7)

    query = "clinic doctor"        k1 = 1.5      b = 0.75
    avgdl = (8+7+7+7+7)/5 = 7.2

    idf("clinic") = idf("doctor") = ln(1 + (5-1+0.5)/(1+0.5)) = ln(4) = 1.38629
    dnorm(D1)     = 1.5 * (1 - 0.75 + 0.75 * 8/7.2)          = 1.625
    tf-part(2)    = 2*2.5 / (2 + 1.625)                       = 1.37931
    tf-part(3)    = 3*2.5 / (3 + 1.625)                       = 1.62162

    score(D1) = 1.38629 * (1.37931 + 1.62162) = 4.16018  -> 4.160

The lecture slide rounds each step (idf = 1.386, tf-parts = 1.379 and 1.622)
and so reports **4.159**.  Both are checked below.
"""
from __future__ import annotations

import math

from src.bm25 import BM25, tokenize

CORPUS = [
    "clinic clinic doctor doctor doctor visit morning early",
    "nurse patient ward medicine fever rest water",
    "report scan test blood sugar diet exercise",
    "checkup healthy routine vitamin sleep walk daily",
    "billing invoice payment receipt cash card total",
]
QUERY = "clinic doctor"


def _fitted():
    return BM25(k1=1.5, b=0.75).fit([tokenize(d) for d in CORPUS])


def test_average_length():
    bm = _fitted()
    assert bm.n_docs == 5
    assert bm.avgdl == 7.2


def test_idf_matches_cs4():
    bm = _fitted()
    assert math.isclose(bm.idf("clinic"), math.log(4), rel_tol=1e-9)
    assert math.isclose(bm.idf("doctor"), math.log(4), rel_tol=1e-9)


def test_missing_term_has_zero_score():
    bm = _fitted()
    assert bm.get_scores(tokenize("zebra"))[0] == 0.0


def test_cs4_worked_example_score():
    """The exact score is 4.160; the per-step-rounded value is 4.159."""
    bm = _fitted()
    score = bm.get_scores(tokenize(QUERY))[0]
    assert round(score, 3) == 4.160, f"expected 4.160, got {score:.5f}"

    # Per-step rounding, exactly as the slide shows it.
    idf = round(bm.idf("clinic"), 3)                       # 1.386
    dnorm = 1.5 * (1 - 0.75 + 0.75 * 8 / 7.2)              # 1.625
    tp = round(2 * 2.5 / (2 + dnorm), 3) + round(3 * 2.5 / (3 + dnorm), 3)
    assert round(idf * tp, 3) == 4.159


def test_top_document_is_d1():
    bm = _fitted()
    top = bm.get_top_n(tokenize(QUERY), n=1)
    assert top[0][0] == 0  # D1
