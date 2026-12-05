"""Memory writes: fact extraction, importance rating and reflection.

All three are LLM calls (``extract``, ``importance``, ``reflect``) and each is
logged with its own ``call_type``.  Rule-based fall-backs keep the pipeline
working even if the model returns malformed JSON.
"""
from __future__ import annotations

from . import llm as llm_mod

EXTRACT_SYS = (
    "You extract durable FACTS about the user from one clinic-desk turn. "
    "Return ONLY JSON of the form "
    '{"facts": [{"key": "city", "value": "Pune", "action": "add"}]} '
    "where every object has EXACTLY the three fields key, value and action. "
    "Use short snake_case keys (name, city, doctor, preferred_time, insurance, "
    "phone, allergy, ...). A greeting, a thanks or small talk yields "
    '{"facts": []}. Do not invent facts.'
)

IMPORTANCE_SYS = (
    "Rate how important it is to remember this event later, 1 (trivial) to 10 "
    "(critical). Bookings, complaints and decisions score high; greetings, "
    "thanks and small talk score 1-3. Return ONLY JSON {\"importance\": n}."
)

REFLECT_SYS = (
    "You write ONE short reflection (2 sentences, first person) that a clinic "
    "assistant should carry from this session into the next. Return ONLY JSON "
    "{\"reflection\": \"...\"}."
)


_META_FIELDS = {"key", "value", "action"}


def _clean_key(k):
    return str(k).strip().lower().replace(" ", "_").replace("-", "_")


def parse_facts(data):
    """Turn the model's JSON into clean ``{key, value, action}`` records.

    Small models often return ``{"name": "X", "value": "X", "action": "add"}``
    instead of using the ``key`` field, so the key name is recovered from the
    non-metadata field when ``key`` is missing.
    """
    if isinstance(data, list):
        facts = data
    elif isinstance(data, dict):
        facts = data.get("facts", [])
        if not facts and "key" in data:
            facts = [data]
    else:
        facts = []
    out = []
    for f in facts:
        if not isinstance(f, dict):
            continue
        action = str(f.get("action", "add")).lower()
        if action not in ("add", "update"):
            action = "add"
        if f.get("key") and f.get("value") is not None:
            out.append({"key": _clean_key(f["key"]),
                        "value": str(f["value"]).strip(), "action": action})
            continue
        # recover key names from the other fields
        cand = [k for k in f if k not in _META_FIELDS]
        for k in cand:
            v = f[k]
            if isinstance(v, (list, dict)):
                continue
            out.append({"key": _clean_key(k), "value": str(v).strip(),
                        "action": action})
    # deduplicate by (key, value)
    seen, uniq = set(), []
    for r in out:
        sig = (r["key"], r["value"])
        if r["value"] and sig not in seen:
            seen.add(sig)
            uniq.append(r)
    return uniq


def extract_facts(text, *, config_name="-", user="U1", session="A", turn=0):
    msgs = [{"role": "system", "content": EXTRACT_SYS},
            {"role": "user", "content": text}]
    data = llm_mod.chat_json(msgs, temperature=0.0, call_type="extract",
                             config_name=config_name, user=user,
                             session=session, turn=turn)
    return parse_facts(data)


def rate_importance(text, kind="episode", *, config_name="-", user="U1",
                    session="A", turn=0):
    # cheap deterministic prior for the obvious cases
    tl = text.lower()
    if kind == "episode":
        if any(w in tl for w in ("book", "appointment", "cancel", "complain",
                                 "refund", "decide", "error", "problem")):
            return 8
    if any(w in tl for w in ("thanks", "thank you", "hello", "hi ", "bye",
                             "how are you")):
        return 2
    msgs = [{"role": "system", "content": IMPORTANCE_SYS},
            {"role": "user", "content": text}]
    data = llm_mod.chat_json(msgs, temperature=0.0, call_type="importance",
                             config_name=config_name, user=user,
                             session=session, turn=turn)
    try:
        n = int(data.get("importance", 5))
    except (TypeError, ValueError):
        n = 5
    return max(1, min(10, n))


def reflect(episode_texts, user_profile, *, config_name="-", user="U1",
            session="A", turn=0):
    body = "Session events:\n" + "\n".join(f"- {t}" for t in episode_texts)
    body += f"\n\nKnown user facts: {user_profile}"
    msgs = [{"role": "system", "content": REFLECT_SYS},
            {"role": "user", "content": body}]
    data = llm_mod.chat_json(msgs, temperature=0.2, call_type="reflect",
                             config_name=config_name, user=user,
                             session=session, turn=turn)
    return data.get("reflection", "").strip() or \
        "This session I handled the patient's requests and kept their preferences."
