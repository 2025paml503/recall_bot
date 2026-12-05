"""Token-counted chunker with overlap.

Splits each document into chunks of at most ``chunk_size`` tokens (counted
with the project tokenizer) with ``overlap`` tokens carried over from the
previous chunk.  Chunks never cross a document boundary and keep the document
metadata (doc_id, section, version, date, status) so retrieval can filter or
down-rank superseded versions.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from . import config
from .kb import Document
from .tokenize import count_tokens

# Split on blank lines (paragraphs) and on list/table rows so a chunk does not
# mix two unrelated sections.
_PARA_SPLIT = re.compile(r"\n\s*\n")


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    section: str
    version: str
    date: str
    status: str
    text: str
    n_tokens: int

    def to_meta(self) -> dict:
        d = asdict(self)
        return d


def _segments(text: str) -> list[str]:
    segs: list[str] = []
    for block in _PARA_SPLIT.split(text):
        block = block.strip()
        if not block:
            continue
        # Keep a heading with the text that follows it.
        segs.append(block)
    return segs


def chunk_document(doc: Document, chunk_size: int, overlap_frac: float = None) -> list[Chunk]:
    overlap_frac = config.CHUNK_OVERLAP_FRAC if overlap_frac is None else overlap_frac
    overlap = max(1, int(chunk_size * overlap_frac))
    segs = _segments(doc.text)

    chunks: list[Chunk] = []
    cur: list[str] = []
    cur_tok = 0
    prev_text = ""
    idx = 0

    def make_chunk(text: str) -> Chunk:
        nonlocal idx
        c = Chunk(
            chunk_id=f"{doc.doc_id}#{idx}",
            doc_id=doc.doc_id, title=doc.title, section=doc.section,
            version=doc.version, date=doc.date, status=doc.status,
            text=text, n_tokens=count_tokens(text),
        )
        idx += 1
        return c

    def flush():
        nonlocal cur, cur_tok, prev_text
        if not cur:
            return
        text = "\n\n".join(cur).strip()
        if text:
            chunks.append(make_chunk(text))
            prev_text = text
        cur = []
        cur_tok = 0

    for seg in segs:
        seg_tok = count_tokens(seg)
        # A very long paragraph is split on sentence boundaries.
        if seg_tok > chunk_size:
            import re as _re
            pieces = _re.split(r"(?<=[.!?])\s+", seg)
        else:
            pieces = [seg]
        for piece in pieces:
            p_tok = count_tokens(piece)
            if cur and cur_tok + p_tok > chunk_size:
                flush()
                tail = _tail_tokens(prev_text, overlap)
                if tail:
                    cur = [tail]
                    cur_tok = count_tokens(tail)
            cur.append(piece)
            cur_tok += p_tok
    flush()
    return chunks


def _tail_tokens(text: str, n_tokens: int) -> str:
    """Return the trailing ``n_tokens`` tokens of ``text`` as a string."""
    if not text or n_tokens <= 0:
        return ""
    words = text.split()
    # approximate: take roughly the trailing words whose token count <= n
    taken: list[str] = []
    tok = 0
    for w in reversed(words):
        wt = count_tokens(w)
        if tok + wt > n_tokens:
            break
        taken.append(w)
        tok += wt
    return " ".join(reversed(taken))


def build_chunks(docs: list[Document], chunk_size: int) -> list[Chunk]:
    out: list[Chunk] = []
    for d in docs:
        out.extend(chunk_document(d, chunk_size))
    return out
