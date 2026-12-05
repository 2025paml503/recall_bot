"""Semantic memory: a CS5-style keyed fact notebook.

Each record: ``{user, key, value, source_turn, date, status}`` where ``status``
is ``active`` or ``superseded``.  An update marks the previous record
superseded (so a stale fact can never win); a forget request deletes the record
from the store and from the index.  Stored on disk so Session B is a fresh
process.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np

from . import config
from .embed import cosine, embed_texts

STORE = config.MEMORY_DIR / "semantic.jsonl"


class SemanticMemory:
    def __init__(self, path: Path = None):
        self.path = path or STORE
        self.records: list[dict] = []
        self._vecs: np.ndarray | None = None
        self.load()

    # ---- persistence --------------------------------------------------
    def load(self):
        self.records = []
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    self.records.append(json.loads(line))
        self._vecs = None

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            for r in self.records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # ---- writes -------------------------------------------------------
    def add(self, user, key, value, source_turn, date=None, action="add"):
        date = date or datetime.now().date().isoformat()
        # nulling out any previous active record for the same key
        for r in self.records:
            if r["user"] == user and r["key"] == key and r["status"] == "active":
                r["status"] = "superseded"
        rec = {"user": user, "key": key, "value": value,
               "source_turn": source_turn, "date": date, "status": "active"}
        self.records.append(rec)
        self._vecs = None
        return rec

    def forget(self, user, key) -> int:
        """Delete every record for ``user``/``key`` from store and index."""
        before = len(self.records)
        self.records = [r for r in self.records
                        if not (r["user"] == user and r["key"] == key)]
        self._vecs = None
        return before - len(self.records)

    def forget_value(self, user, value_substr) -> int:
        """Delete records whose value contains ``value_substr`` (case-insens.)."""
        before = len(self.records)
        vs = value_substr.lower()
        self.records = [r for r in self.records
                        if not (r["user"] == user and vs in str(r["value"]).lower())]
        self._vecs = None
        return before - len(self.records)

    # ---- reads --------------------------------------------------------
    def active(self, user=None) -> list[dict]:
        return [r for r in self.records if r["status"] == "active"
                and (user is None or r["user"] == user)]

    def get(self, user, key):
        for r in self.records:
            if r["user"] == user and r["key"] == key and r["status"] == "active":
                return r
        return None

    def _text(self, r) -> str:
        return f"{r['key']}: {r['value']}"

    def _ensure_vecs(self, config_name="-", session="-", turn=0, log=True):
        if self._vecs is None:
            if self.records:
                self._vecs = embed_texts([self._text(r) for r in self.records],
                                         config_name=config_name, log=log,
                                         session=session, turn=turn)
            else:
                self._vecs = np.zeros((0, config.EMBED_DIM), dtype=np.float32)

    def search(self, user, query_vec, k=5, log=True, config_name="-",
               session="-", turn=0) -> list[tuple]:
        """Return ``[(record, cosine)]`` over active records of ``user``."""
        act = self.active(user)
        if not act:
            return []
        self._ensure_vecs(config_name=config_name, session=session, turn=turn,
                          log=log)
        idx = [i for i, r in enumerate(self.records)
               if r["status"] == "active" and r["user"] == user]
        sims = [(self.records[i], cosine(query_vec, self._vecs[i])) for i in idx]
        sims.sort(key=lambda t: -t[1])
        return sims[:k]
