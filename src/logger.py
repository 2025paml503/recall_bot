"""Mandatory call logging (``logs/calls.jsonl``).

One line is appended for every LLM, embedding and tool call, exactly as the
problem statement specifies.  The current ``run_id`` is a module global that
scripts set with :func:`set_run`.
"""
from __future__ import annotations

import datetime
import json
import os
import time

from . import config

RUN_ID = os.environ.get("RECALLBOT_RUN_ID", "r01")


def set_run(run_id: str) -> None:
    global RUN_ID
    RUN_ID = run_id


def get_run() -> str:
    return RUN_ID


def log_call(config_name, user, session, turn, call_type, model,
             input_tokens, output_tokens, retrieved_tokens, start):
    """Append one line to ``logs/calls.jsonl``.

    ``start`` is ``time.time()`` taken just before the call so that
    ``latency_ms`` is the measured wall-clock latency.
    """
    rec = {
        "ts": datetime.datetime.now().astimezone().isoformat(),
        "run_id": RUN_ID,
        "config": config_name,
        "user": user,
        "session": session,
        "turn": turn,
        "call_type": call_type,
        "model": model,
        "input_tokens": int(input_tokens),
        "output_tokens": int(output_tokens),
        "retrieved_tokens": int(retrieved_tokens),
        "latency_ms": int((time.time() - start) * 1000),
    }
    config.LOG_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.CALL_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


def read_log():
    """Yield every record in the call log."""
    if not config.CALL_LOG.exists():
        return
    with open(config.CALL_LOG, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)
