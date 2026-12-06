"""Run the whole experiment end to end (Tasks 2, 4 and the evaluation).

    python scripts/run_all.py

Every session is a separate ``python`` process.  Produces the canonical
``logs/calls.jsonl``, ``results/probe_results.csv``, ``results/hit_rate.csv``
and the plots.  Run ``scripts/build_index.py`` once before this.
"""
from __future__ import annotations

import os
import subprocess
import sys

import argparse
import datetime

from common import ROOT, reset_db, reset_memory  # noqa: F401

from src import config

PY = sys.executable

# The canonical run disables the disk cache so every call is really made and
# therefore written to logs/calls.jsonl (nothing is served from cache).
ENV = dict(os.environ, RECALLBOT_NO_CACHE="1")


def run(args, tee=None):
    print("\n$ python", " ".join(args), flush=True)
    if not tee:
        subprocess.run([PY, "-u"] + args, check=True, cwd=str(ROOT), env=ENV)
        return
    # The captured output contains characters the Windows cp1252 code page
    # cannot encode (probe replies contain the rupee sign), so force UTF-8 on
    # the child's pipe and decode as UTF-8 here.  Without this the child dies
    # with UnicodeEncodeError inside its final print(), long after it has
    # already written its results file.
    child_env = dict(ENV, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    try:
        out = subprocess.run([PY, "-u"] + args, check=True, cwd=str(ROOT),
                             capture_output=True, text=True, encoding="utf-8",
                             errors="replace", env=child_env)
    except subprocess.CalledProcessError as exc:
        # keep the evidence so the failing step can be diagnosed
        partial = (exc.stdout or "") + (exc.stderr or "")
        (ROOT / tee).write_text(partial, encoding="utf-8")
        print(partial[-2000:])
        raise
    (ROOT / tee).write_text(out.stdout + out.stderr, encoding="utf-8")
    print(out.stdout[-2000:])


def reset_results():
    for name in ["ablation.csv", "token_totals.csv", "hit_rate.csv",
                 "probe_results.csv"]:
        p = ROOT / "results" / name
        if p.exists():
            p.unlink()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default=datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
    tag = ap.parse_args().tag
    print(f"=== RUNNING ALL EXPERIMENTS (tag={tag}) ===")
    reset_results()
    # Start the canonical run with a fresh call log so that every number in the
    # ablation / cost / report comes from this run only.
    if config.CALL_LOG.exists():
        config.CALL_LOG.unlink()

    # ---- Task 2: short-term memory strategies (Session A only) ---------
    for strat in ["full", "trim", "summary"]:
        reset_memory()
        reset_db()
        run(["scripts/run_session.py", "--config", strat, "--session", "A",
             "--run-id", f"r_{strat}_{tag}"])

    # ---- Task 4: ablation over the four memory configurations ----------
    for cfg in ["no_rag", "hybrid", "hybrid_sem", "hybrid_mem"]:
        reset_memory()
        reset_db()
        run(["scripts/run_session.py", "--config", cfg, "--session", "A",
             "--run-id", f"r_{cfg}_{tag}"])
        run(["scripts/run_session.py", "--config", cfg, "--session", "B",
             "--run-id", f"r_{cfg}_{tag}"])
        run(["scripts/run_probes.py", "--config", cfg, "--which", "probes",
             "--run-id", f"r_{cfg}_{tag}_probe"])

    # memory now holds the hybrid_mem state after Session B
    run(["scripts/run_probes.py", "--config", "hybrid_mem", "--which",
         "surprise", "--run-id", f"r_surprise_{tag}"])

    # ---- evaluation ----------------------------------------------------
    run(["scripts/make_diagram.py"])
    run(["scripts/eval_retrieval.py"])
    run(["scripts/eval_nlu.py"], tee="results/nlu_eval.txt")
    run(["scripts/quality_rubric.py", "--tag", tag])
    run(["scripts/memory_eval.py", "--tag", tag])
    run(["scripts/analyze.py"], tee="results/analyze.txt")
    run(["scripts/error_analysis.py"], tee="results/error_analysis.txt")
    
    run(["scripts/cost.py"], tee="results/cost_report.txt")
    run(["scripts/index_sizing.py"], tee="results/index_sizing.txt")
    run(["scripts/make_report.py"], tee="results/report_build.txt")
    print("\nALL DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
