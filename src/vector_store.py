"""Vector store: metadata + embeddings, flat (NumPy) or HNSW (FAISS).

Used for the knowledge-base index, the semantic-memory index and the episodic
index.  Every record keeps its metadata (doc id, version, user, date, status)
so retrieval can filter or down-rank.  FAISS is optional; a NumPy flat search
is always available and is the reference used to measure HNSW recall.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import config


class VectorStore:
    def __init__(self, dim: int = None, index_type: str = "flat"):
        self.dim = dim or config.EMBED_DIM
        self.index_type = index_type
        self.meta: list[dict] = []
        self.vectors: np.ndarray = np.zeros((0, self.dim), dtype=np.float32)
        self._faiss = None
        self._faiss_index = None

    # ------------------------------------------------------------------ #
    def _ensure_faiss(self):
        if self._faiss is None:
            try:
                import faiss  # type: ignore
                self._faiss = faiss
            except Exception:  # pragma: no cover
                self._faiss = False
        return self._faiss

    def build(self, meta: list[dict], vectors: np.ndarray,
              index_type: str | None = None):
        self.meta = list(meta)
        self.vectors = np.asarray(vectors, dtype=np.float32)
        if self.vectors.size:
            self.dim = self.vectors.shape[1]
        if index_type:
            self.index_type = index_type
        self._build_faiss()
        return self

    def _build_faiss(self):
        if self.index_type != "hnsw" or self.vectors.size == 0:
            self._faiss_index = None
            return
        faiss = self._ensure_faiss()
        if not faiss:  # pragma: no cover
            self.index_type = "flat"
            self._faiss_index = None
            return
        index = faiss.IndexHNSWFlat(self.dim, 16)   # M = 16
        index.hnsw.efConstruction = 200
        index.hnsw.efSearch = 64
        index.add(self.vectors)
        self._faiss_index = index

    def add(self, meta: dict | list, vectors: np.ndarray):
        if isinstance(meta, dict):
            meta = [meta]
        vectors = np.atleast_2d(np.asarray(vectors, dtype=np.float32))
        self.meta.extend(meta)
        self.vectors = np.vstack([self.vectors, vectors]) if self.vectors.size \
            else vectors
        self._build_faiss()

    # ------------------------------------------------------------------ #
    def _norm(self):
        norms = np.linalg.norm(self.vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return self.vectors / norms

    def search(self, query: np.ndarray, k: int = 5, allowed=None,
               ef_search: int | None = None):
        """Cosine search.  ``allowed`` is an optional list of row indices."""
        n = len(self.meta)
        if n == 0:
            return []
        q = np.asarray(query, dtype=np.float32).ravel()
        qn = np.linalg.norm(q) or 1.0

        if self._faiss_index is not None and allowed is None:
            if ef_search:
                self._faiss_index.hnsw.efSearch = ef_search
            qq = (q / qn).reshape(1, -1).astype(np.float32)
            D, I = self._faiss_index.search(qq, min(k, n))
            return [(int(i), float(d)) for d, i in zip(D[0], I[0]) if i >= 0]

        mat = self._norm()
        sims = (mat @ (q / qn))
        order = np.argsort(-sims)
        out = []
        for i in order:
            if allowed is not None and i not in allowed:
                continue
            out.append((int(i), float(sims[i])))
            if len(out) >= k:
                break
        return out

    # ------------------------------------------------------------------ #
    def save(self, folder: Path, name: str):
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / f"{name}.npy", self.vectors)
        (folder / f"{name}.meta.json").write_text(
            json.dumps(self.meta, ensure_ascii=False), encoding="utf-8")
        (folder / f"{name}.cfg.json").write_text(
            json.dumps({"dim": self.dim, "index_type": self.index_type}),
            encoding="utf-8")

    @classmethod
    def load(cls, folder: Path, name: str) -> "VectorStore":
        cfg = json.loads((folder / f"{name}.cfg.json").read_text(encoding="utf-8"))
        meta = json.loads((folder / f"{name}.meta.json").read_text(encoding="utf-8"))
        vecs = np.load(folder / f"{name}.npy")
        return cls(dim=cfg["dim"], index_type=cfg.get("index_type", "flat")).build(
            meta, vecs)
