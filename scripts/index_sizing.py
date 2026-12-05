"""Vector-index sizing and latency/recall measurement (Task 5b).

    python scripts/index_sizing.py

1. Estimate the number of vectors after one year and the memory for a flat
   float32 index and for HNSW (M = 16) using the CS3 per-vector formula.
2. Measure query latency of flat vs HNSW on 100,000 vectors (the real KB
   vectors padded with random ones) and HNSW recall against flat on the real
   kb_questions.
"""
from __future__ import annotations

import sys
import time

import numpy as np

from common import ROOT, kb_index_dir, load_json  # noqa: F401

from src import config
from src.retrieval import KBSearcher
from src.vector_store import VectorStore

DIM = config.EMBED_DIM
DAILY_USERS = config.DAILY_USERS
TURNS_PER_DAY = 45            # turns in the test conversation
KB_CHUNKS = 76               # 60 (128-token) + 16 (512-token) approximately
SEM_FACTS_PER_USER = 8
EPI_PER_USER = 6             # ~4 events + 1 reflection + slack


def bytes_flat(n, dim=DIM):
    return n * dim * 4


def bytes_hnsw(n, dim=DIM, M=16):
    # CS3 formula: vector + links (M neighbours each way) + a level byte.
    return n * (dim * 4 + M * 2 * 4 + 4)


def main():
    n_sem = DAILY_USERS * SEM_FACTS_PER_USER
    n_epi = DAILY_USERS * EPI_PER_USER
    n_total = KB_CHUNKS + n_sem + n_epi
    print("=== Task 5(b) estimate after one year ===")
    print(f"knowledge-base chunks          : {KB_CHUNKS}")
    print(f"semantic records ({DAILY_USERS} users)   : {n_sem:,}")
    print(f"episodic records ({DAILY_USERS} users)   : {n_epi:,}")
    print(f"total vectors                  : {n_total:,}")
    print(f"flat float32 memory            : {bytes_flat(n_total)/1e6:,.1f} MB")
    print(f"HNSW (M=16) memory             : {bytes_hnsw(n_total)/1e6:,.1f} MB")

    # ---- latency measurement on 100k vectors --------------------------
    rng = np.random.default_rng(0)
    store = KBSearcher.from_store(kb_index_dir(config.CHUNK_SIZES[0]),
                                  f"kb_{config.CHUNK_SIZES[0]}")
    real = store.store.vectors
    pad = rng.standard_normal((100_000 - len(real), DIM)).astype(np.float32)
    allvecs = np.vstack([real, pad])
    meta = [{"id": i} for i in range(len(allvecs))]
    q = allvecs[0] + 0.01 * rng.standard_normal(DIM).astype(np.float32)

    flat = VectorStore(dim=DIM, index_type="flat").build(meta, allvecs)
    t0 = time.time()
    for _ in range(20):
        flat.search(q, k=5)
    t_flat = (time.time() - t0) / 20 * 1000

    hnsw = VectorStore(dim=DIM, index_type="hnsw").build(meta, allvecs)
    ok = hnsw._faiss_index is not None
    if ok:
        t0 = time.time()
        for _ in range(20):
            hnsw.search(q, k=5, ef_search=64)
        t_hnsw = (time.time() - t0) / 20 * 1000
    else:
        t_hnsw = float("nan")

    print(f"\n=== latency on {len(allvecs):,} vectors ===")
    print(f"flat  : {t_flat:.2f} ms/query")
    print(f"HNSW  : {t_hnsw:.2f} ms/query  (faiss available={ok})")

    # ---- HNSW recall vs flat on the real questions --------------------
    if ok:
        data = load_json(ROOT / "data" / "kb_questions.json")["questions"]
        from src.embed import embed_texts
        qvecs = embed_texts([x["question"] for x in data], log=False)
        rec = []
        for qv in qvecs:
            flat_ids = [i for i, _ in flat.search(qv, k=5)]
            hnsw_ids = [i for i, _ in hnsw.search(qv, k=5, ef_search=64)]
            rec.append(len(set(flat_ids) & set(hnsw_ids)) / 5)
        print(f"HNSW recall@5 vs flat (kb_questions): {np.mean(rec):.2f}")
    print("\nRecommendation: HNSW (M=16, ef_search=64) for the full deployment;")
    print("a flat index is fine for the 76-chunk demo corpus.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
