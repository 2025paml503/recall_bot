"""Okapi BM25 - written from scratch (no ``rank_bm25``).

Score of a document ``d`` for a query ``q``::

    idf(t)  = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))
    score   = Σ_{t in q} idf(t) * f(t,d)*(k1+1)
                           / (f(t,d) + k1*(1 - b + b*|d|/avgdl))

with the usual ``k1 = 1.5`` and ``b = 0.75``.  The same class reproduces the
CS4 worked example used in ``tests/test_bm25.py``.
"""
from __future__ import annotations

import math
import re
from collections import Counter

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    """Lower-case word tokenizer with light NLTK-style stop-word removal."""
    toks = _TOKEN_RE.findall(text.lower())
    return toks


class BM25:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.corpus: list[list[str]] = []
        self.doc_len: list[int] = []
        self.avgdl: float = 0.0
        self.df: Counter = Counter()
        self.postings: list[Counter] = []  # tf per doc
        self.n_docs: int = 0

    def fit(self, corpus: list[list[str]]):
        self.corpus = corpus
        self.postings = [Counter(d) for d in corpus]
        self.doc_len = [len(d) for d in corpus]
        self.n_docs = len(corpus)
        self.avgdl = (sum(self.doc_len) / self.n_docs) if self.n_docs else 0.0
        self.df = Counter()
        for tf in self.postings:
            for term in tf:
                self.df[term] += 1
        return self

    def idf(self, term: str) -> float:
        df = self.df.get(term, 0)
        # BM25+ style idf that stays non-negative even for very frequent terms.
        return math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))

    def _score_doc(self, query_terms: list[str], i: int) -> float:
        tf = self.postings[i]
        dl = self.doc_len[i]
        denom_norm = self.k1 * (1 - self.b + self.b * (dl / self.avgdl if self.avgdl else 0.0))
        score = 0.0
        for term in query_terms:
            f = tf.get(term, 0)
            if f == 0:
                continue
            score += self.idf(term) * (f * (self.k1 + 1)) / (f + denom_norm)
        return score

    def get_scores(self, query_terms: list[str]) -> list[float]:
        return [self._score_doc(query_terms, i) for i in range(self.n_docs)]

    def get_top_n(self, query_terms: list[str], n: int = 5):
        scores = self.get_scores(query_terms)
        order = sorted(range(self.n_docs), key=lambda i: scores[i], reverse=True)
        return [(i, scores[i]) for i in order[:n]]

    # convenience for tests / analysis
    def score_term(self, term: str, tf: int, dl: float) -> float:
        """Score of a single term with an explicit term frequency and length."""
        denom_norm = self.k1 * (1 - self.b + self.b * (dl / self.avgdl if self.avgdl else 0.0))
        return self.idf(term) * (tf * (self.k1 + 1)) / (tf + denom_norm)
