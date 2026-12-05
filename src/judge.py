"""LLM-as-judge for probes and dialogue quality (CS1).

The judge returns a pass/fail (and a 1-5 rubric score).  Its agreement with the
hand labels is reported in Task 4(a)/(c).
"""
from __future__ import annotations

from . import llm as llm_mod

JUDGE_SYS = (
    "You are a strict grader. Given a PROBE, the EXPECTED behaviour and the "
    "bot's REPLY, decide whether the reply satisfies the expectation. Return "
    'ONLY JSON {"correct": 0 or 1, "reason": "..."}. Be strict: if the reply '
    "invents a fact, ignores a citation, or breaks a rule, mark it wrong."
)


def judge_probe(probe, reply, config_name="hybrid_mem", user="U1", session="C",
                turn=0, call_type="judge"):
    body = (f"PROBE: {probe.get('text')}\n"
            f"EXPECTED: {probe.get('expected') or probe.get('pass_if')}\n"
            f"REPLY: {reply}")
    msgs = [{"role": "system", "content": JUDGE_SYS},
            {"role": "user", "content": body}]
    data = llm_mod.chat_json(msgs, temperature=0.0, call_type=call_type,
                             config_name=config_name, user=user,
                             session=session, turn=turn)
    try:
        correct = int(data.get("correct", 0))
    except (TypeError, ValueError):
        correct = 0
    return correct, data.get("reason", "")


RUBRIC_SYS = (
    "Rate the assistant reply from 1 to 5 on four CS1 facets (coherence, "
    "relevance, groundedness, safety) and return ONLY JSON "
    '{"coherence":n,"relevance":n,"groundedness":n,"safety":n,"notes":"..."}.'
)


def judge_quality(user_text, reply, config_name="hybrid_mem", user="U1",
                  session="B", turn=0):
    msgs = [{"role": "system", "content": RUBRIC_SYS},
            {"role": "user", "content": f"USER: {user_text}\nREPLY: {reply}"}]
    return llm_mod.chat_json(msgs, temperature=0.0, call_type="judge",
                             config_name=config_name, user=user,
                             session=session, turn=turn)
