"""Hit rate@1/@3/@5 for dense, BM25 and hybrid at both chunk sizes (Task 3b).

    python scripts/eval_retrieval.py

Writes ``results/hit_rate.csv`` (method, chunk_size, k, question_id, hit) and
prints a breakdown for the code questions, the paraphrased questions and the
new-version questions (the twist C breakdown).
"""
from __future__ import annotations

import csv
import sys

from common import ROOT, kb_index_dir, load_json  # noqa: F401
import numpy as np

from src import config
from src.embed import embed_texts
from src.retrieval import KBSearcher


def hit_at(searcher, question, method, k, qvec):
    hits = searcher.search(question["question"], k=k, method=method,
                           query_vec=qvec)
    return 1 if any(h.chunk["doc_id"] == question["doc_id"] for h in hits) else 0


def main():
    data = load_json(ROOT / "data" / "kb_questions.json")
    questions = data["questions"]
    qvecs = embed_texts([q["question"] for q in questions],
                        config_name="-", log=False)

    rows = []
    summary = {}
    for size in config.CHUNK_SIZES:
        searcher = KBSearcher.from_store(kb_index_dir(size), f"kb_{size}")
        for method in ("dense", "bm25", "hybrid"):
            for k in (1, 3, 5):
                hits = [hit_at(searcher, q, method, k, qvecs[i])
                        for i, q in enumerate(questions)]
                overall = sum(hits) / len(hits)
                summary[(size, method, k)] = (overall, hits)
                for q, h in zip(questions, hits):
                    rows.append({"method": method, "chunk_size": size, "k": k,
                                 "question_id": q["id"], "hit": h})

    out = ROOT / "results" / "hit_rate.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["method", "chunk_size", "k",
                                          "question_id", "hit"])
        w.writeheader()
        w.writerows(rows)

    types = {}
    for i, q in enumerate(questions):
        types.setdefault(q["type"], []).append(i)

    print(f"{'size':>5} {'method':<7} {'k':>2} {'overall':>8} "
          f"{'code':>7} {'paraphr':>8} {'newver':>7}")
    for size in config.CHUNK_SIZES:
        for method in ("dense", "bm25", "hybrid"):
            for k in (1, 3, 5):
                overall, hits = summary[(size, method, k)]

                def sub(t):
                    idx = types.get(t, [])
                    return sum(hits[i] for i in idx) / len(idx) if idx else 0.0

                print(f"{size:>5} {method:<7} {k:>2} {overall:>8.2f} "
                      f"{sub('code'):>7.2f} {sub('paraphrase'):>8.2f} "
                      f"{sub('new_version'):>7.2f}")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
