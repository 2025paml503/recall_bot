"""Knowledge-base loading.

Each document is a markdown file in ``data/kb`` whose first line is a JSON
metadata comment::

    <!-- meta: {"doc_id": "...", "title": "...", "section": "...",
                 "version": "2026", "date": "2026-01-01",
                 "status": "active"} -->

``status`` is one of ``active`` or ``superseded``.  Superseded documents are
still indexed (so old invoices can be explained) but they are down-ranked at
retrieval time so the newer version wins.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import date

from . import config

_META_RE = re.compile(r"<!--\s*meta:\s*(\{.*?\})\s*-->")


@dataclass
class Document:
    doc_id: str
    title: str
    section: str
    version: str
    date: str
    status: str
    text: str
    path: str
    supersedes: str | None = None
    superseded_by: str | None = None

    @property
    def is_active(self) -> bool:
        return self.status.lower() == "active"

    def parsed_date(self) -> date:
        try:
            return date.fromisoformat(self.date)
        except ValueError:
            return date(1970, 1, 1)


def parse_doc(path) -> Document:
    raw = path.read_text(encoding="utf-8")
    meta = {}
    m = _META_RE.search(raw)
    if m:
        meta = json.loads(m.group(1))
    body = raw[m.end():].strip() if m else raw.strip()
    return Document(
        doc_id=meta.get("doc_id", path.stem),
        title=meta.get("title", path.stem),
        section=meta.get("section", "General"),
        version=str(meta.get("version", "")),
        date=meta.get("date", ""),
        status=meta.get("status", "active"),
        text=body,
        path=path.name,
        supersedes=meta.get("supersedes"),
        superseded_by=meta.get("superseded_by"),
    )


def load_documents(kb_dir=None) -> list[Document]:
    kb_dir = kb_dir or config.KB_DIR
    docs = [parse_doc(p) for p in sorted(kb_dir.glob("*.md"))]
    return docs


def corpus_stats(docs: list[Document]) -> dict:
    words = sum(len(d.text.split()) for d in docs)
    codes = set(extract_codes("\n".join(d.text for d in docs)))
    return {"documents": len(docs), "words": words, "codes": len(codes),
            "codes_list": sorted(codes)}


# A code is an uppercase token with a hyphen and digits, e.g. LAB-CBC,
# CONS-GEN, DR-101, INS-GOLD, PKG-DIAB, E-101, SLOT-AM, APT-1001, GR-02.
_CODE_RE = re.compile(r"\b[A-Z]{2,4}-[A-Z0-9]{2,6}\b")


def extract_codes(text: str) -> list[str]:
    return sorted(set(_CODE_RE.findall(text)))
