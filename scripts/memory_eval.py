"""Task 3(c)/(d)/(e) evidence: semantic precision/recall, episodic weighting
comparison and the context-assembly table.

    python scripts/memory_eval.py

Run after ``run_all.py`` (it reads ``memory/`` and the KB index).
"""
from __future__ import annotations

import json
import sys

from common import ROOT, kb_index_dir, load_json  # noqa: F401

import argparse
from src import logger
ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="latest")
args = ap.parse_args()
logger.set_run("r_memval_"+ ap.parse_args().tag)

from src import config
# from src.agent import RecallBot
from src.embed import embed_one
from src.episodic_memory import EpisodicMemory
# from src.retrieval import KBSearcher
from src.semantic_memory import SemanticMemory

OUT = ROOT / "results" / "memory_report.txt"


def norm(s):
    return str(s).lower().strip()


def main():
    lines = []
    convo = load_json(ROOT / "data" / "test_conversation.json")
    planted = convo["planted_facts"]
    sem = SemanticMemory()
    active = [r for r in sem.records if r["status"] == "active"]

    # ---- semantic precision / recall (3c) -----------------------------
    golden = {(f["key"], norm(f["value"])) for f in planted}
    got = {(r["key"], norm(r["value"])) for r in active}
    # a planted fact is recalled if the key matches and the value overlaps
    recalled = 0
    for k, v in golden:
        if any(gk == k and (v in gv or gv in v) for gk, gv in got):
            recalled += 1
    precision = len([1 for k, v in got if any(gk == k and (v in gv or gv in v)
                                               for gk, gv in golden)]) / max(1, len(got))
    recall = recalled / len(golden)

    lines.append("=== Task 3(c) semantic memory ===")
    lines.append(f"planted facts : {len(planted)}")
    lines.append(f"stored active : {len(active)} records")
    lines.append(f"precision     : {precision:.2f}")
    lines.append(f"recall        : {recall:.2f}")
    lines.append("records:")
    for r in sem.records:
        lines.append(f"  [{r['status']:>10}] {r['key']} = {r['value']} "
                     f"(turn {r['source_turn']})")
    superseded = [r for r in sem.records if r["status"] == "superseded"]
    lines.append(f"superseded (update evidence): "
                 f"{[(r['key'], r['value']) for r in superseded]}")
    forgotten_absent = all(r["key"] != "phone" for r in active)
    lines.append(f"forgotten key 'phone' absent from store: {forgotten_absent}")

    # ---- episodic weightings (3d) -------------------------------------
    epi = EpisodicMemory()
    q = embed_one("what did I book and was there a problem")
    w_main = config.EPISODIC_WEIGHTS
    w_alt = config.EPISODIC_WEIGHTS_ALT
    lines.append("\n=== Task 3(d) episodic memory ===")
    lines.append(f"weights kept       : {w_main}")
    lines.append(f"alternative weights: {w_alt}")
    main_hits = epi.search("U1", q, k=3, weights=w_main)
    alt_hits = epi.search("U1", q, k=3, weights=w_alt)
    lines.append("kept weighting top-3   :")
    for e, s, parts in main_hits:
        lines.append(f"  {s:.3f} {parts} :: {e['text'][:60]}")
    lines.append("alternative weighting top-3:")
    for e, s, parts in alt_hits:
        lines.append(f"  {s:.3f} {parts} :: {e['text'][:60]}")
    refl = [e for e in epi.entries if e["kind"] == "reflection"]
    lines.append(f"reflections in stream: {len(refl)}")
    for r in refl:
        lines.append(f"  {r['text'][:100]}")

    # ---- context-assembly table (3e) ----------------------------------
    # searcher = KBSearcher.from_store(kb_index_dir(config.CHUNK_SIZES[0]),
    #                                  f"kb_{config.CHUNK_SIZES[0]}")
    # bot = RecallBot(config_name="hybrid_mem", history_strategy="trim",
    #                 chunk_size=config.CHUNK_SIZES[0], user="U1", searcher=searcher)
    # bot.turn_index = 30
    # bot.state.session = "B"
    # bot.respond("What is the refund window for a 2026 cancellation?", session="B")
    # tbl = bot.prompt_tables.get(bot.turn_index)
    # lines.append("\n=== Task 3(e) context-assembly table (Session B turn) ===")
    # if tbl:
    #     lines.append(f"{'part':<32}{'tokens':>8}  {'memory type':<20}home")
    #     for row in tbl["table"]:
    #         lines.append(f"{row['part']:<32}{row['tokens']:>8}  "
    #                      f"{row['memory_type']:<20}{row['home']}")
    #     lines.append(f"{'TOTAL (capped)':<32}{tbl['total']:>8} / window {tbl['window']}")
    #     for row in tbl["table"]:
    #         if row["citations"]:
    #             lines.append(f"  cites [{row['part']}]: {row['citations']}")

    # ---- context-assembly table (3e): a REAL session B turn, read from disk ---
    TURN = 31       
    path = ROOT / "results" / "session_hybrid_mem_trim_B.jsonl"
    recs = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()
            if l.strip()]
    rec = next(r for r in recs if r["turn"] == TURN))
    tbl = rec.get("context")
    lines.append(f"\n=== Task 3(e) context-assembly table (Session B turn) {TURN} ===")
    lines.append(f"user turn : {rec['text']}")
    if tbl: 
        lines.append(f"{'part':<32}{'tokens':>8}  {'memory type':<20}home")
        for row in tbl["table"]:
            lines.append(f"{row['part']:<32}{row['tokens']:>8}  "
                         f"{row['memory_type']:<20}{row['home']}")      
        total = sum(row["tokens"] for row in tbl["table"])
        lines.append(f"{'TOTAL (capped)':<32}{total:>8} / window {tbl['window']}")
        for row in tbl["table"]:
            if row["citations"]:
                lines.append(f"  cites [{row['part']}]: {row['citations']}")
    lines.append(f"bot reply : {rec['reply']}")

    text = "\n".join(lines)
    OUT.write_text(text, encoding="utf-8")
    print(text)
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
