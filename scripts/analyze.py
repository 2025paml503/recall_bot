"""Ablation table and token plots from ``logs/calls.jsonl`` (Tasks 2b, 4a).

    python scripts/analyze.py

Writes ``results/ablation.csv`` and ``results/plots/*.png``.  Every number is
computed from the log; nothing is typed in by hand.
"""
from __future__ import annotations

import csv
import json
import statistics
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import ROOT  # noqa: F401

from src import config, logger

ABLATION = ["no_rag", "hybrid", "hybrid_sem", "hybrid_mem"]
HISTORY = ["full", "trim", "summary"]
CATS = ["R", "U", "F", "E", "K", "N", "S"]


def load_calls():
    return list(logger.read_log())


def per_config(calls):
    stats = defaultdict(lambda: {"in": [], "out": [], "lat": [], "total": 0,
                                 "calls": 0, "retr": []})
    for r in calls:
        s = stats[r["config"]]
        s["calls"] += 1
        s["total"] += r["input_tokens"] + r["output_tokens"]
        if r["call_type"] == "chat":
            s["in"].append(r["input_tokens"])
            s["out"].append(r["output_tokens"])
            s["lat"].append(r["latency_ms"])
            s["retr"].append(r["retrieved_tokens"])
    return stats


def load_probe_accuracy():
    path = ROOT / "results" / "probe_results.csv"
    acc = defaultdict(lambda: defaultdict(list))
    if not path.exists():
        return acc
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            acc[row["config"]][row["category"]].append(int(row["correct"]))
    return acc


def main():
    calls = load_calls()
    stats = per_config(calls)
    probe_acc = load_probe_accuracy()

    out = ROOT / "results" / "ablation.csv"
    fields = (["config", "mean_input_tokens", "mean_output_tokens",
               "median_latency_ms", "total_tokens", "calls"]
              + [f"acc_{c}" for c in CATS] + ["acc_overall"])
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(fields)
        for cfg in ABLATION + HISTORY:
            s = stats.get(cfg)
            if not s or not s["in"]:
                continue
            cats = probe_acc.get(cfg, {})
            cat_acc = []
            for c in CATS:
                v = cats.get(c, [])
                cat_acc.append(round(sum(v) / len(v), 3) if v else "")
            allv = [x for c in CATS for x in cats.get(c, [])]
            overall = round(sum(allv) / len(allv), 3) if allv else ""
            w.writerow([cfg, round(statistics.mean(s["in"]), 1),
                        round(statistics.mean(s["out"]), 1),
                        int(statistics.median(s["lat"])), s["total"],
                        s["calls"]] + cat_acc + [overall])
    print(f"wrote {out}")

    # ---- Task 2(b): input tokens per turn for the three strategies -----
    plt.figure(figsize=(8, 4.5))
    for cfg in HISTORY:
        s = stats.get(cfg)
        if not s:
            continue
        turns = sorted(set())
        # rebuild per-turn input tokens for chat calls
        series = defaultdict(int)
        for r in calls:
            if r["config"] == cfg and r["call_type"] == "chat":
                series[r["turn"]] += r["input_tokens"]
        xs = sorted(series)
        ys = [series[x] for x in xs]
        plt.plot(xs, ys, marker="o", label=cfg, markersize=3)
    plt.xlabel("turn")
    plt.ylabel("input tokens (chat calls)")
    plt.title("Task 2(b): input tokens per turn by short-term strategy")
    plt.legend()
    plt.tight_layout()
    plot = ROOT / "results" / "plots" / "input_tokens_per_turn.png"
    plt.savefig(plot, dpi=120)
    print(f"wrote {plot}")

    # ---- total tokens including summary overhead ----------------------
    tot = ROOT / "results" / "token_totals.csv"
    with open(tot, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["strategy", "total_input", "total_output", "summary_tokens",
                    "grand_total"])
        for cfg in HISTORY:
            s = stats.get(cfg)
            if not s:
                continue
            ti = sum(s["in"])
            to = sum(s["out"])
            summ = sum(r["input_tokens"] + r["output_tokens"] for r in calls
                       if r["config"] == cfg and r["call_type"] == "summary")
            w.writerow([cfg, ti, to, summ, ti + to])
    print(f"wrote {tot}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
