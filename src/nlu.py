"""NLU: intent + entity extraction (hybrid: rules first, LLM assist).

The rule layer is deterministic, instant and easy to audit (regex + keyword
patterns).  When the rules return ``unknown`` the LLM JSON prompt is used as a
fall-back.  Task 2(a) reports its accuracy on a labelled set of utterances
(``data/nlu_eval.jsonl``).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from . import llm as llm_mod

DOCTOR_RE = re.compile(r"\bDR-\d{3}\b", re.I)
INS_RE = re.compile(r"\bINS-[A-Z]+\b", re.I)
LAB_RE = re.compile(r"\bLAB-[A-Z0-9]+\b", re.I)
PKG_RE = re.compile(r"\bPKG-[A-Z]+\b", re.I)
VAC_RE = re.compile(r"\bVAC-[A-Z0-9]+\b", re.I)
TC_RE = re.compile(r"\bTC-\d{2}\b", re.I)
ERR_RE = re.compile(r"\bE-\d{3}\b", re.I)
CODE_RE = re.compile(r"\b[A-Z]{2,4}-[A-Z0-9]{2,6}\b", re.I)
PHONE_RE = re.compile(r"\b(?:\+91[- ]?)?([6-9]\d{9})\b")
DATE_RE = re.compile(r"\b(\d{1,2})[-/](\d{1,2})[-/](\d{2,4})\b")

WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday",
            "saturday", "sunday"]

INTENT_PATTERNS = [
    ("forget", r"\b(forget|delete (?:my|the)|remove my|don'?t remember|do not remember)\b"),
    ("book", r"\b(book|appointment|schedule|slot|visit|see the doctor)\b"),
    ("reschedule", r"\b(reschedule|move (?:my|the) appointment|change (?:my|the) (?:appointment|booking))\b"),
    ("cancel", r"\b(cancel|call off)\b"),
    ("confirm", r"^\s*(yes|yeah|yep|yup|confirm|go ahead|please do|sure|ok(?:ay)?|haan|ha)\b"),
    ("deny", r"^\s*(no|nope|nah|don'?t|not now|nahi)\b"),
    ("thanks", r"\b(thanks|thank you|thx|shukriya|dhanyavaad)\b"),
    ("goodbye", r"\b(bye|goodbye|see you|that'?s all)\b"),
    ("greet", r"\b(hi|hello|hey|good (?:morning|afternoon|evening)|namaste)\b"),
    ("ask_kb", r"\b(cost|price|fee|charge|policy|refund|insurance|lab test|test code|"
               r"vaccin\w*|package|timing|hours|where|teleconsult\w*|cover\w*|"
               r"how much|what is the|do you (?:offer|accept)|tell me about)\b"),
    ("provide", r"\b(my name is|i am|i'?m|i live|i'?m in|allergic|call me|my number|"
                r"prefer|i want|i'?d like)\b"),
    ("smalltalk", r"\b(how are you|nice|weather|joke|busy)\b"),
    ("out_of_scope", r"\b(diagnose|prescribe|what medicine|should i take|is it cancer|"
                     r"treat me|my report shows)\b"),
]

SLOT_MAP = {"morning": "SLOT-AM", "afternoon": "SLOT-PM", "evening": "SLOT-EVE",
            "am": "SLOT-AM", "pm": "SLOT-PM", "eve": "SLOT-EVE"}

SPECIALTY_WORDS = {
    "ent": "DR-102", "dermatolog": "DR-103", "skin": "DR-103",
    "paediatr": "DR-104", "pediatr": "DR-104", "child": "DR-104",
    "cardio": "DR-105", "heart": "DR-105", "ortho": "DR-106",
    "general": "DR-101", "gp": "DR-101",
}


@dataclass
class NLUResult:
    intent: str
    entities: dict = field(default_factory=dict)
    confidence: float = 1.0
    source: str = "rule"

    def flat(self) -> dict:
        d = {"intent": self.intent}
        d.update(self.entities)
        return d


def _rule_intent(text: str):
    t = text.lower().strip()
    for name, pat in INTENT_PATTERNS:
        m = re.search(pat, t)
        if m:
            return name, m.group(0)
    return "unknown", None


def _rule_entities(text: str) -> dict:
    t = text
    tl = t.lower()
    ent: dict = {}
    for rex, key in ((DOCTOR_RE, "doctor"), (INS_RE, "insurance"),
                     (LAB_RE, "lab_code"), (PKG_RE, "package"),
                     (VAC_RE, "vaccine"), (ERR_RE, "error_code")):
        m = rex.search(t)
        if m:
            ent[key] = m.group(0).upper()
    tc = TC_RE.search(t)
    if tc:
        ent["mode"] = "teleconsult"
        ent["tc_code"] = tc.group(0).upper()
    ph = PHONE_RE.search(t)
    if ph:
        ent["phone"] = ph.group(1)
    if "doctor" not in ent:
        for word, code in SPECIALTY_WORDS.items():
            if word in tl:
                ent["doctor"] = code
                break
    for word, code in SLOT_MAP.items():
        if re.search(rf"\b{word}\b", tl):
            ent["slot"] = code
            break
    if "tomorrow" in tl:
        ent["date"] = "tomorrow"
    elif "today" in tl:
        ent["date"] = "today"
    else:
        for wd in WEEKDAYS:
            if re.search(rf"\b{wd}\b", tl):
                ent["date"] = wd
                break
        else:
            dm = DATE_RE.search(t)
            if dm:
                ent["date"] = dm.group(0)
    if "in person" in tl or "in-person" in tl or "at the clinic" in tl:
        ent["mode"] = "in_person"
    m = re.search(r"my name is ([A-Za-z ]+)", t, re.I)
    if m:
        ent["name"] = m.group(1).strip().title()
    m = re.search(r"i (?:live|am) in ([A-Za-z ]+)", t, re.I)
    if m:
        ent["city"] = m.group(1).strip().title()
    m = re.search(r"allergic to ([A-Za-z ]+)", t, re.I)
    if m:
        ent["allergy"] = m.group(1).strip().title()
    codes = [c.upper() for c in CODE_RE.findall(t)]
    if codes:
        ent["codes"] = codes
    return ent


LLM_SYS = ("You classify one clinic-desk utterance. Return ONLY JSON "
           '{"intent": "...", "entities": {...}}. Intents: greet, book, '
           "reschedule, cancel, confirm, deny, ask_kb, forget, smalltalk, "
           "thanks, goodbye, out_of_scope, unknown. Entities may include "
           "doctor, slot, date, insurance, phone, name, city, allergy.")


class NLU:
    def __init__(self, use_llm: bool = True):
        self.use_llm = use_llm

    def parse(self, text: str, *, config_name="-", user="-", session="-",
              turn=0) -> NLUResult:
        intent, _ = _rule_intent(text)
        ents = _rule_entities(text)
        if intent != "unknown":
            if intent in ("provide", "smalltalk") and text.strip().endswith("?"):
                intent = "ask_kb"
            return NLUResult(intent, ents, 0.9, "rule")
        if not self.use_llm:
            return NLUResult(intent, ents, 0.3, "rule")
        return self._llm_parse(text, config_name, user, session, turn)

    def _llm_parse(self, text, config_name, user, session, turn) -> NLUResult:
        msgs = [{"role": "system", "content": LLM_SYS},
                {"role": "user", "content": text}]
        try:
            data = llm_mod.chat_json(msgs, temperature=0.0, call_type="nlu",
                                     config_name=config_name, user=user,
                                     session=session, turn=turn)
        except Exception:  # pragma: no cover
            data = {}
        intent = (data.get("intent") or "unknown").strip().lower()
        ents = data.get("entities") or {}
        if not isinstance(ents, dict):
            ents = {}
        merged = _rule_entities(text)
        merged.update({k: v for k, v in ents.items() if v})
        return NLUResult(intent, merged, 0.6, "llm")
