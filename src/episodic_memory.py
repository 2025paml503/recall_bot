"""Episodic memory: a time-stamped memory stream (CS5 / Generative Agents).

Each entry is ``{user, ts, text, importance, kind, turn, session}`` with
``kind`` in ``{episode, reflection}`` and an ``importance`` from 1 to 10.

Retrieval score (all three signals, each normalised to 0..1)::

    score = w_rec * recency + w_imp * (importance/10) + w_rel * relevance

where ``recency = RECENCY_DECAY ** hours_since`` (0.99/hour by default) and
``relevance`` is the cosine similarity to the query.  Reflections are written
at the end of a session and are retrieved like any other entry.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import config
from .embed import cosine, embed_texts

STORE = config.MEMORY_DIR / "episodic.jsonl"


def _parse_ts(ts: str) -> datetime:
    return datetime.fromisoformat(ts)


class EpisodicMemory:
    def __init__(self, path: Path = None):
        self.path = path or STORE
        self.entries: list[dict] = []
        self._vecs: np.ndarray | None = None
        self.load()

    # ---- persistence --------------------------------------------------
    def load(self):
        self.entries = []
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    self.entries.append(json.loads(line))
        self._vecs = None

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            for e in self.entries:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")

    # ---- writes -------------------------------------------------------
    def add(self, user, text, importance, turn=0, session="A",
            kind="episode", ts=None):
        ts = ts or datetime.now().astimezone().isoformat()
        entry = {"user": user, "ts": ts, "text": text,
                 "importance": int(importance), "kind": kind,
                 "turn": turn, "session": session}
        self.entries.append(entry)
        self._vecs = None
        return entry

    def remove_mentioning(self, user, substr) -> int:
        """Redact entries that mention a forgotten fact (after a restart)."""
        s = substr.lower()
        before = len(self.entries)
        self.entries = [e for e in self.entries
                        if not (e["user"] == user and s in e["text"].lower())]
        self._vecs = None
        return before - len(self.entries)

    # ---- reads --------------------------------------------------------
    def _ensure_vecs(self, config_name="-", session="-", turn=0):
        if self._vecs is None:
            if self.entries:
                self._vecs = embed_texts([e["text"] for e in self.entries],
                                         config_name=config_name, log=True,
                                         session=session, turn=turn)
            else:
                self._vecs = np.zeros((0, config.EMBED_DIM), dtype=np.float32)

    def search(self, user, query_vec, k=5, weights=None, now=None,
               config_name="-", session="-", turn=0):
        w = weights or config.EPISODIC_WEIGHTS
        now = now or datetime.now(timezone.utc)
        self._ensure_vecs(config_name=config_name, session=session, turn=turn)
        out = []
        for i, e in enumerate(self.entries):
            if e["user"] != user:
                continue
            ts = _parse_ts(e["ts"])
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            hours = max(0.0, (now - ts.astimezone(timezone.utc)).total_seconds() / 3600.0)
            recency = config.RECENCY_DECAY ** hours
            importance = e["importance"] / 10.0
            relevance = max(0.0, cosine(query_vec, self._vecs[i]))
            score = (w["recency"] * recency + w["importance"] * importance +
                     w["relevance"] * relevance)
            out.append((e, score, {"recency": recency, "importance": importance,
                                   "relevance": relevance}))
        out.sort(key=lambda t: -t[1])
        return out[:k]
