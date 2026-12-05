"""Hybrid retrieval: ``search_kb(query)``.

Combines a dense (embedding) retriever, a BM25 retriever written from scratch
and Reciprocal Rank Fusion.  Superseded document versions are down-ranked so
the current version wins (the CS4 "stale chunk" fix).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import config
from .bm25 import BM25, tokenize
from .chunker import Chunk, build_chunks
from .kb import Document, load_documents
from .rrf import rrf_fuse
from .vector_store import VectorStore

SUPERSEDED_PENALTY = 0.5  # multiply cosine / rank weight of superseded chunks


@dataclass
class Hit:
    chunk: dict
    score: float
    method: str
    dense_rank: int | None = None
    bm25_rank: int | None = None


class KBSearcher:
    """Retrieval over one chunk size."""

    def __init__(self, chunks: list[Chunk], vectors: np.ndarray,
                 index_type: str = "flat"):
        self.chunks = chunks
        self.meta = [c.to_meta() for c in chunks]
        self.store = VectorStore(dim=vectors.shape[1] if vectors.size else config.EMBED_DIM,
                                 index_type=index_type).build(self.meta, vectors)
        self.bm25 = BM25().fit([tokenize(c.text) for c in chunks])
        self._id_to_idx = {c.chunk_id: i for i, c in enumerate(chunks)}

    # ---- individual methods -------------------------------------------
    def dense_search(self, query: str, k: int = 5, query_vec=None) -> list[Hit]:
        if query_vec is None:
            from .embed import embed_one
            query_vec = embed_one(query)
        raw = self.store.search(query_vec, k=max(k * 2, k))
        hits = []
        for rank, (i, sim) in enumerate(raw, start=1):
            m = self.store.meta[i]
            score = sim * (SUPERSEDED_PENALTY if m["status"] != "active" else 1.0)
            hits.append(Hit(m, score, "dense", dense_rank=rank))
        hits.sort(key=lambda h: -h.score)
        return hits[:k]

    def bm25_search(self, query: str, k: int = 5) -> list[Hit]:
        terms = tokenize(query)
        scores = self.bm25.get_scores(terms)
        order = sorted(range(len(scores)), key=lambda i: -scores[i])
        hits = []
        for rank, i in enumerate(order, start=1):
            if scores[i] <= 0:
                continue
            m = self.meta[i]
            pen = SUPERSEDED_PENALTY if m["status"] != "active" else 1.0
            hits.append(Hit(m, scores[i] * pen, "bm25", bm25_rank=rank))
        hits.sort(key=lambda h: -h.score)
        return hits[:k]

    def hybrid_search(self, query: str, k: int = 5, k_rrf: int = None,
                      query_vec=None) -> list[Hit]:
        k_rrf = k_rrf or config.RRF_K
        terms = tokenize(query)
        b_scores = self.bm25.get_scores(terms)
        b_order = [i for i in sorted(range(len(b_scores)), key=lambda i: -b_scores[i])
                   if b_scores[i] > 0]
        dense = self.dense_search(query, k=max(k * 3, 10), query_vec=query_vec)
        d_order = [self._index_of(h.chunk["chunk_id"]) for h in dense]

        fused = rrf_fuse([d_order, b_order], k=k_rrf)
        d_rank = {idx: r + 1 for r, idx in enumerate(d_order)}
        b_rank = {idx: r + 1 for r, idx in enumerate(b_order)}
        out = []
        for idx, sc in fused[:k]:
            m = self.meta[idx]
            pen = SUPERSEDED_PENALTY if m["status"] != "active" else 1.0
            out.append(Hit(m, sc * pen, "hybrid",
                           dense_rank=d_rank.get(idx), bm25_rank=b_rank.get(idx)))
        out.sort(key=lambda h: -h.score)
        return out

    def search(self, query: str, k: int = 5, method: str = "hybrid",
               query_vec=None) -> list[Hit]:
        if method == "dense":
            return self.dense_search(query, k, query_vec=query_vec)
        if method == "bm25":
            return self.bm25_search(query, k)
        return self.hybrid_search(query, k, query_vec=query_vec)

    def _index_of(self, chunk_id: str) -> int:
        return self._id_to_idx.get(chunk_id, -1)

    # ---- dev helpers ---------------------------------------------------
    def to_store(self, folder: Path, name: str):
        self.store.save(folder, name)
        (folder / f"{name}.chunks.json").write_text(
            json.dumps(self.meta, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def from_store(cls, folder: Path, name: str) -> "KBSearcher":
        store = VectorStore.load(folder, name)
        chunks = [Chunk(**m) for m in store.meta]
        obj = cls.__new__(cls)
        obj.chunks = chunks
        obj.meta = store.meta
        obj.store = store
        obj.bm25 = BM25().fit([tokenize(c.text) for c in chunks])
        obj._id_to_idx = {c.chunk_id: i for i, c in enumerate(chunks)}
        return obj


def build_searcher(chunk_size: int, index_type: str = "flat",
                   docs: list[Document] | None = None, embed: bool = True) -> KBSearcher:
    docs = docs or load_documents()
    chunks = build_chunks(docs, chunk_size)
    if embed:
        from .embed import embed_texts
        vecs = embed_texts([c.text for c in chunks])
    else:  # pragma: no cover
        vecs = np.zeros((len(chunks), config.EMBED_DIM), dtype=np.float32)
    return KBSearcher(chunks, vecs, index_type=index_type)
