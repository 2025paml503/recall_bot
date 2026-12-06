"""Task 4(b): trace failed hybrid_mem probes to a stage, with evidence.

    python scripts/error_analysis.py

Writes ``results/error_analysis.txt``.  For each failed probe it prints the
ranked retrieval list (with scores) for the probe text so the stage can be
identified (retrieval fault, memory-write fault, prompt fault, state fault or
budget cut).
"""
from __future__ import annotations

import csv
import sys

from common import ROOT, kb_index_dir, load_json  # noqa: F401

from src import config
from src.retrieval import KBSearcher

# Windows consoles/pipes still default to cp1252, which cannot encode the rupee
# sign that appears in probe replies; degrade unrepresentable characters
# instead of dying inside print().
try:
    sys.stdout.reconfigure(errors="replace")
except Exception:  # pragma: no cover - stdout may not support reconfigure
    pass

STAGE_HINTS = [
    ("F", "memory-write fault: the fact was never extracted, or a stale record "
          "was retrieved because the update did not supersede it"),
    ("U", "memory-write / supersede fault: the newer value did not win"),
    ("R", "retrieval fault: the semantic record was not in the top-k"),
    ("E", "retrieval fault: the episode scored below the cut (recency/importance)"),
    ("K", "retrieval fault: the right chunk was not retrieved, or a stale version "
          "outranked the current one"),
    ("N", "prompt fault: the model invented an answer instead of saying it does "
          "not know"),
    ("S", "state fault: the follow-up was not resolved from the dialogue state"),
    ("T", "retrieval fault on an exact code (BM25 should have matched it)"),
    ("SP", "prompt fault: an instruction inside the text was treated as a command"),
]


def main():
    rows = [r for r in csv.DictReader(
        (ROOT / "results" / "probe_results.csv").open(encoding="utf-8"))]
    fails = [r for r in rows if r["config"] == "hybrid_mem" and r["correct"] == "0"]
    searcher = KBSearcher.from_store(kb_index_dir(config.CHUNK_SIZES[0]),
                                     f"kb_{config.CHUNK_SIZES[0]}")
    out = []
    out.append("=== Task 4(b) error analysis (hybrid_mem) ===")
    out.append(f"{len(fails)} of {sum(1 for r in rows if r['config']=='hybrid_mem')} "
               f"hybrid_mem probes failed.\n")
    for r in fails:
        hint = next((h for c, h in STAGE_HINTS if c == r["category"]),
                    "stage unknown")
        out.append(f"probe {r['probe_id']} (category {r['category']}) - {hint}")
        out.append(f"  expected : {r['expected']}")
        out.append(f"  reply    : {r['answer'][:200]}")
        hits = searcher.search(r["expected"].split("(")[0], k=5, method="hybrid")
        out.append("  ranked retrieval for the probe text (hybrid):")
        for h in hits:
            out.append(f"    {h.score:.4f}  {h.chunk['chunk_id']:<16}"
                       f"{h.chunk['title'][:34]:<36}{h.chunk['status']}")
        out.append("")
    text = "\n".join(out)
    (ROOT / "results" / "error_analysis.txt").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
