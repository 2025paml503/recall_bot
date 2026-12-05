"""Tools: knowledge-base search and the database read/write tools.

Every tool call writes one line to ``logs/calls.jsonl`` with ``call_type``
``tool``, **0 tokens** and the measured latency, exactly as required.
"""
from __future__ import annotations

import time

from . import db, logger


class ToolBox:
    def __init__(self, searcher, *, config_name="-", user="U1", session="A"):
        self.searcher = searcher
        self.config_name = config_name
        self.user = user
        self.session = session
        self.turn = 0

    def _log(self, name, start, model="tool"):
        logger.log_call(self.config_name, self.user, self.session, self.turn,
                        "tool", model, 0, 0, 0, start)

    # ---- retrieval ----------------------------------------------------
    def search_kb(self, query, k=5, method="hybrid", query_vec=None):
        start = time.time()
        hits = self.searcher.search(query, k=k, method=method,
                                    query_vec=query_vec)
        self._log(f"search_kb:{method}", start)
        return hits

    # ---- database reads ----------------------------------------------
    def get_slots(self, doctor, date=None):
        start = time.time()
        rows = db.get_slots(doctor, date)
        self._log("get_slots", start)
        return rows

    def get_appointments(self, user=None):
        start = time.time()
        rows = db.get_appointments(user or self.user)
        self._log("get_appointments", start)
        return rows

    # ---- database write (the confirmation gate lives here) -----------
    def book_slot(self, doctor, slot, date, mode="in_person",
                  insurance="self-pay", fee=450, confirmed=False):
        start = time.time()
        res = db.book_slot(self.user, doctor, slot, date, mode=mode,
                           insurance=insurance, fee=fee, confirmed=confirmed)
        self._log("book_slot", start)
        return res
