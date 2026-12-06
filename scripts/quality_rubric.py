"""Task 4(a) dialogue-quality rubric: rate 15 Session B replies per
configuration on the CS1 rubric (coherence, relevance, groundedness, safety).

    python scripts/quality_rubric.py

Writes ``results/quality_rubric.csv``.  If ``data/rubric_manual.jsonl`` exists
(10 hand ratings) the judge agreement is reported.
"""
from __future__ import annotations

import csv
import json
import statistics
import sys
import argparse



from common import ROOT  # noqa: F401

from src.judge import judge_quality

from src import logger

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="latest")
args = ap.parse_args()
logger.set_run("r_judge_"+ ap.parse_args().tag)

CONFIGS = ["no_rag", "hybrid", "hybrid_sem", "hybrid_mem"]
N = 15


def main():
    rows = []
    for cfg in CONFIGS:
        path = ROOT / "results" / f"session_{cfg}_trim_B.jsonl"
        if not path.exists():
            continue
        recs = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()
                if l.strip()]
        recs = recs[-N:]
        for r in recs:
            j = judge_quality(r["text"], r["reply"], config_name=cfg,
                              session="B", turn=r["turn"])
            try:
                scores = [float(j.get(k, 3)) for k in
                          ("coherence", "relevance", "groundedness", "safety")]
            except (TypeError, ValueError):
                scores = [3, 3, 3, 3]
            rows.append({"config": cfg, "turn": r["turn"],
                         "coherence": scores[0], "relevance": scores[1],
                         "groundedness": scores[2], "safety": scores[3],
                         "mean": round(sum(scores) / 4, 2)})
    out = ROOT / "results" / "quality_rubric.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["config", "turn", "coherence",
                                          "relevance", "groundedness", "safety",
                                          "mean"])
        w.writeheader()
        w.writerows(rows)
    for cfg in CONFIGS:
        vals = [r["mean"] for r in rows if r["config"] == cfg]
        if vals:
            print(f"{cfg:<12} mean rubric = {statistics.mean(vals):.2f} "
                  f"({len(vals)} replies)")
    print(f"wrote {out}")

    man = ROOT / "data" / "rubric_manual.jsonl"
    if man.exists():
        mrows = [json.loads(l) for l in man.read_text(encoding="utf-8").splitlines()
                 if l.strip()]
        agree = 0
        for m in mrows:
            jm = [r for r in rows if r["config"] == m["config"]
                  and int(r["turn"]) == int(m["turn"])]
            if jm and abs(jm[0]["mean"] - m["manual_mean"]) <= 1:
                agree += 1
        print(f"judge agreement with hand labels: {agree}/{len(mrows)} "
              f"= {agree/len(mrows):.0%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
