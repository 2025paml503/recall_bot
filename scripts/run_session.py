"""Run one scripted session (A or B) for one configuration.

    python scripts/run_session.py --config hybrid_mem --history trim --session A

Session A and Session B are deliberately run as **separate processes** so that
anything the bot knows in Session B must come from disk.
"""
from __future__ import annotations

import argparse
import json
import sys

from common import ROOT, kb_index_dir, load_json  # noqa: F401

from src import config, logger
from src.agent import RecallBot
from src.retrieval import KBSearcher


def load_searcher(chunk_size, use_rag):
    if not use_rag:
        return None
    return KBSearcher.from_store(kb_index_dir(chunk_size), f"kb_{chunk_size}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="hybrid_mem")
    ap.add_argument("--history", default="trim")
    ap.add_argument("--session", default="A")
    ap.add_argument("--chunk-size", type=int, default=config.CHUNK_SIZES[0])
    ap.add_argument("--user", default="U1")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--limit", type=int, default=0,
                    help="only run the first N turns (for a quick smoke test)")
    args = ap.parse_args()

    if args.run_id:
        logger.set_run(args.run_id)
    use_rag = args.config != "no_rag"
    searcher = load_searcher(args.chunk_size, use_rag)
    bot = RecallBot(config_name=args.config, history_strategy=args.history,
                    chunk_size=args.chunk_size, user=args.user,
                    searcher=searcher)

    convo = load_json(ROOT / "data" / "test_conversation.json")
    turns = [t for t in convo["turns"] if t["session"] == args.session]
    if args.limit:
        turns = turns[:args.limit]

    out_path = ROOT / "results" / f"session_{args.config}_{args.history}_{args.session}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for t in turns:
            bot.turn_index = t["turn"] - 1
            reply = bot.respond(t["text"], session=args.session)
            f.write(json.dumps({"turn": t["turn"], "text": t["text"],
                                "reply": reply,
                                "context": bot.prompt_tables.get(bot.turn_index)
                                }, ensure_ascii=False) + "\n")
            print(f"[{args.session} t{t['turn']}] {t['text']}\n   -> {reply}\n")

    if args.session == "A":
        refl = bot.end_session(session="A")
        if refl:
            print("== reflection (Session A) ==")
            print(refl)
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
