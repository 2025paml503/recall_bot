"""Token economics (Task 5a).

    python scripts/cost.py

Reads the measured tokens per turn from ``logs/calls.jsonl`` for the ``trim``
and ``hybrid_mem`` chat calls and estimates the monthly cost for the variant's
daily users, with and without prompt caching of the fixed prefix.
"""
from __future__ import annotations

import sys
from collections import defaultdict

from common import ROOT  # noqa: F401

from src import config, logger
from src.skills import load_system_prompt, load_task_steps
from src.tokenize import count_tokens

# CS3 lecture price table (USD per 1,000,000 tokens).  Rows are the ones
# published in the CS3 slide deck; we price the hosted row that matches the
# model family used for the delivery (a small open chat model).
PRICE_TABLE = {
    "gpt-4o-mini":        {"input": 0.15, "output": 0.60, "cache_read": 0.075},
    "gpt-4o":             {"input": 2.50, "output": 10.00, "cache_read": 1.25},
    "claude-3.5-sonnet":  {"input": 3.00, "output": 15.00, "cache_read": 0.30},
    "gemini-1.5-flash":   {"input": 0.075, "output": 0.30, "cache_read": 0.019},
    "llama3.2-8b-local":  {"input": 0.0, "output": 0.0, "cache_read": 0.0},
}
MODEL_ROW = "gpt-4o-mini"
MIN_CACHEABLE = 1024  # tokens; typical hosted minimum for prompt caching

TURNS = 45
DAYS = 30
USERS = config.DAILY_USERS


def measured_tokens(calls):
    """Mean input/output tokens per chat turn for a configuration."""
    per_turn = defaultdict(lambda: {"in": 0, "out": 0})
    for r in calls:
        if r["call_type"] != "chat":
            continue
        key = r["config"]
        per_turn[key]["in"] += r["input_tokens"]
        per_turn[key]["out"] += r["output_tokens"]
        per_turn[key].setdefault("n", 0)
        per_turn[key]["n"] += 1
    return per_turn


def main():
    calls = list(logger.read_log())
    if not calls:
        print("no log lines yet - run the sessions first")
        return 1
    cfg_stats = {}
    for r in calls:
        if r["call_type"] != "chat":
            continue
        s = cfg_stats.setdefault(r["config"], {"in": 0, "out": 0, "n": 0})
        s["in"] += r["input_tokens"]
        s["out"] += r["output_tokens"]
        s["n"] += 1

    prefix = count_tokens(load_system_prompt().text) + \
        count_tokens(load_task_steps().text)
    print(f"fixed prefix (system prompt + task steps): {prefix} tokens")
    print(f"minimum cacheable length                 : {MIN_CACHEABLE} tokens")
    print(f"prefix reaches minimum cacheable?         : "
          f"{'YES' if prefix >= MIN_CACHEABLE else 'NO'}\n")

    price = PRICE_TABLE[MODEL_ROW]
    print(f"price row: {MODEL_ROW}  {price}\n")
    hdr = f"{'config':<12}{'in/turn':>9}{'out/turn':>9}{'monthly $':>12}{'cached $':>12}"
    print(hdr)
    print("-" * len(hdr))
    for cfg in ("trim", "hybrid_mem"):
        s = cfg_stats.get(cfg)
        if not s:
            continue
        in_pt = s["in"] / s["n"]
        out_pt = s["out"] / s["n"]
        calls_month = USERS * TURNS * DAYS
        cost = calls_month * (in_pt * price["input"] +
                              out_pt * price["output"]) / 1e6
        # cached prefix: the fixed prefix is billed at the cache-read price
        c_in_pt = max(0.0, in_pt - prefix)
        cached = calls_month * (c_in_pt * price["input"] +
                                prefix * price["cache_read"] +
                                out_pt * price["output"]) / 1e6
        print(f"{cfg:<12}{in_pt:>9.0f}{out_pt:>9.0f}{cost:>12,.0f}{cached:>12,.0f}")
    print(f"\n(Uses {USERS:,} users x {TURNS} turns x {DAYS} days = "
          f"{USERS*TURNS*DAYS:,} calls/month.)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
