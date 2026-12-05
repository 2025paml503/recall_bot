"""Measure NLU intent accuracy on the labelled set (Task 2a).

    python scripts/eval_nlu.py

Runs the rule layer only (deterministic, no API cost) and prints an accuracy
plus a per-utterance confusion list for the report.
"""
from __future__ import annotations

import sys
from pathlib import Path

from common import ROOT  # noqa: F401

from src.nlu import NLU


def main():
    path = ROOT / "data" / "nlu_eval.jsonl"
    rows = [__import__("json").loads(l) for l in
            path.read_text(encoding="utf-8").splitlines() if l.strip()]
    nlu = NLU(use_llm=False)
    correct = 0
    print(f"{'gold':<14}{'pred':<14}{'ok'}")
    print("-" * 34)
    for r in rows:
        pred = nlu.parse(r["text"]).intent
        ok = pred == r["intent"]
        correct += ok
        print(f"{r['intent']:<14}{pred:<14}{'Y' if ok else 'N'}  {r['text'][:40]}")
    acc = correct / len(rows)
    print("-" * 34)
    print(f"intent accuracy: {correct}/{len(rows)} = {acc:.1%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
