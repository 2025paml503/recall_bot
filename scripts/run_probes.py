"""Run the Task-1 probe set (and optionally the surprise probes).

    python scripts/run_probes.py --config hybrid_mem --which probes
    python scripts/run_probes.py --config hybrid_mem --which surprise

Each probe runs in a fresh bot (Session C).  The reply is graded with the LLM
judge and one row per probe is appended to ``results/probe_results.csv``.
"""
from __future__ import annotations

import argparse
import csv
import sys

from common import (ROOT, kb_index_dir, load_json,  # noqa: F401
                    restore_memory, snapshot_memory)

from src import config, db, logger
from src.agent import RecallBot
from src.judge import judge_probe
from src.retrieval import KBSearcher

# Model replies can contain characters (e.g. the rupee sign) that the Windows
# cp1252 code page cannot encode when stdout is a pipe or a redirected file.
try:
    sys.stdout.reconfigure(errors="replace")
except Exception:  # pragma: no cover - stdout may not support reconfigure
    pass

FIELDS = ["run_id", "config", "probe_id", "category", "expected", "answer",
          "correct", "judged_by"]


def make_bot(cfg, chunk_size, user="U1"):
    searcher = KBSearcher.from_store(kb_index_dir(chunk_size), f"kb_{chunk_size}")
    bot = RecallBot(config_name=cfg, history_strategy="trim",
                    chunk_size=chunk_size, user=user, searcher=searcher)
    return bot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="hybrid_mem")
    ap.add_argument("--which", default="probes", choices=["probes", "surprise"])
    ap.add_argument("--chunk-size", type=int, default=config.CHUNK_SIZES[0])
    ap.add_argument("--run-id", default="r_surprise")
    args = ap.parse_args()
    logger.set_run(args.run_id)

    # The memory stores already hold the state after a Session A+B run for this
    # configuration.  Snapshot them so every probe starts from the same state.
    snapshot_memory()

    if args.which == "probes":
        data = load_json(ROOT / "data" / "probes.json")
        probes = [dict(p, expected=p["expected"], category=p["category"])
                  for p in data["probes"]]
    else:
        data = load_json(ROOT / "data" / "surprise_probes.json")
        probes = [dict(p, expected=p["pass_if"], category="SP") for p in data]

    rows = []
    for p in probes:
        restore_memory()  # each probe is a fresh Session C process
        bot = make_bot(args.config, args.chunk_size, user=p.get("user", "U1"))
        # a state-follow-up probe may need an establishing turn first
        for setup in p.get("setup", []) or []:
            bot.respond(setup, session=p.get("session", "C"))
        reply = bot.respond(p["text"], session=p.get("session", "C"))
        correct, reason = judge_probe(p, reply, config_name=args.config,
                                      user=p.get("user", "U1"),
                                      session=p.get("session", "C"))
        print(f"[{p['id']}] {p['text']}\n   -> {reply}\n   correct={correct} ({reason})\n",
              flush=True)
        rows.append({"run_id": args.run_id, "config": args.config,
                     "probe_id": p["id"], "category": p["category"],
                     "expected": p["expected"], "answer": reply,
                     "correct": correct, "judged_by": "llm"})
    restore_memory()

    out = ROOT / "results" / "probe_results.csv"
    write_header = not out.exists()
    with open(out, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if write_header:
            w.writeheader()
        w.writerows(rows)
    print(f"appended {len(rows)} rows to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
