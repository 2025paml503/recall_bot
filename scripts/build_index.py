"""Build and persist the knowledge-base indices (both chunk sizes).

    python scripts/build_index.py

Embeds every chunk with the project embedding model and stores a flat index
(plus metadata) under ``index/kb_<size>/``.  Also reports corpus statistics
(documents, words, codes) used in Task 1/3(a).
"""
from __future__ import annotations

import sys

from common import ROOT, kb_index_dir  # noqa: F401  (sets sys.path)

from src import config
from src.embed import embed_texts
from src.kb import corpus_stats, extract_codes, load_documents
from src.retrieval import build_searcher


def main():
    docs = load_documents()
    stats = corpus_stats(docs)
    print(f"documents : {stats['documents']}")
    print(f"words     : {stats['words']}")
    print(f"codes     : {stats['codes']}")
    print("codes     :", ", ".join(stats["codes_list"]))

    for size in config.CHUNK_SIZES:
        print(f"\n=== chunk size {size} ===")
        chunks_vecs = None
        searcher = build_searcher(size, index_type="flat", docs=docs, embed=False)
        vecs = embed_texts([c.text for c in searcher.chunks],
                           config_name="-", log=False)
        searcher.store.build(searcher.meta, vecs, index_type="flat")
        d = kb_index_dir(size)
        searcher.to_store(d, f"kb_{size}")
        n = len(searcher.chunks)
        avg = sum(c.n_tokens for c in searcher.chunks) / max(1, n)
        print(f"chunks    : {n}   avg tokens/chunk: {avg:.1f}")
        print(f"saved to  : {d}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
