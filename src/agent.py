"""RecallBot - the dialogue pipeline that ties everything together.

Implements the CS2 loop: NLU -> state tracker -> dialogue manager -> tools ->
memory -> NLG, with a mandatory call log.  Supports the four Task-4
configurations (no_rag, hybrid, hybrid_sem, hybrid_mem) and the three
short-term-memory strategies (full, trim, summary).
"""
from __future__ import annotations

import datetime
import time

from . import config, db, extraction
from . import llm as llm_mod
from . import logger
from . import retrieval as _retrieval
from .context import ContextAssembler
from .embed import embed_one
from .episodic_memory import EpisodicMemory
from .nlu import NLU
from .semantic_memory import SemanticMemory
from .skills import load_system_prompt, load_task_steps
from .state import DialogueState
from .tokenize import count_tokens
from .tools import ToolBox

TOOLS_DESC = ("search_kb(query), get_slots(doctor,date), "
              "get_appointments(user), book_slot(doctor,slot,date,mode,"
              "insurance,fee,confirmed)")

FALLBACK = ("I'm sorry, I don't have that in the clinic knowledge base. "
            "Would you like me to connect you to the appointment desk?")

_FEE = {"DR-101": 450, "DR-102": 750, "DR-103": 750, "DR-104": 550,
        "DR-105": 950, "DR-106": 750}


class RecallBot:
    def __init__(self, *, config_name="hybrid_mem", history_strategy="trim",
                 chunk_size=128, user="U1", searcher=None):
        # ``config_name`` is what gets logged.  The Task-2 names (full, trim,
        # summary) denote a short-term-memory strategy on top of the full
        # (hybrid_mem) memory pipeline, so map them to mem_config=hybrid_mem.
        self.config_name = config_name
        if config_name in ("full", "trim", "summary"):
            self.mem_config = "hybrid_mem"
            self.history_strategy = config_name
        else:
            self.mem_config = config_name
            self.history_strategy = history_strategy
        self.chunk_size = chunk_size
        self.user = user
        self.searcher = searcher  # KBSearcher (None for no_rag)
        db.init_db()
        self.semantic = SemanticMemory()
        self.episodic = EpisodicMemory()
        self.nlu = NLU()
        self.assembler = ContextAssembler()
        self.sys_skill = load_system_prompt()
        self.task_skill = load_task_steps()
        self.tools = ToolBox(self.searcher, config_name=config_name, user=user)
        self.state = DialogueState(user=user)
        self.rolling_summary = ""
        self.turn_index = 0
        self.prompt_tables = {}

    # ------------------------------------------------------------------ #
    def _retrieve_semantic(self, query, query_vec, k=None):
        if self.mem_config not in ("hybrid_sem", "hybrid_mem"):
            return []
        return self.semantic.search(self.user, query_vec,
                                    k=k or config.SEM_TOP_K,
                                    config_name=self.config_name,
                                    session=self.state.session,
                                    turn=self.turn_index)

    def _retrieve_episodic(self, query, query_vec, k=None, weights=None):
        if self.mem_config != "hybrid_mem":
            return []
        return self.episodic.search(self.user, query_vec,
                                    k=k or config.EPI_TOP_K, weights=weights,
                                    config_name=self.config_name,
                                    session=self.state.session,
                                    turn=self.turn_index)

    def _retrieve_kb(self, query, k=None, query_vec=None):
        k = k or config.DEFAULT_TOP_K
        if self.mem_config == "no_rag" or self.searcher is None:
            return []
        return self.tools.search_kb(query, k=k, method="hybrid",
                                    query_vec=query_vec)

    def _retrieved_tokens(self, kb_hits, sem_hits, epi_hits):
        t = 0
        for h in kb_hits:
            t += count_tokens(h.chunk["text"])
        for r, _ in sem_hits:
            t += count_tokens(f"{r['key']}: {r['value']}")
        for e, _, _ in epi_hits:
            t += count_tokens(e["text"])
        return t

    # ---- short-term memory strategies ---------------------------------
    def _history_messages(self):
        hist = self.state.history
        if self.history_strategy == "full":
            return list(hist)
        if self.history_strategy == "trim":
            k = config.WINDOW_K
            return hist[-2 * k:]  # k turns = 2k messages
        # summary strategy: rolling summary + last 2 turns
        out = []
        if self.rolling_summary:
            out.append(("summary", self.rolling_summary))
        out.extend(hist[-4:])
        return out

    def _maybe_summarize(self):
        if self.history_strategy != "summary":
            return
        # keep a rolling summary once the history grows, plus the last 2 turns
        if len(self.state.history) < 2 * config.WINDOW_K + 2:
            return
        early = self.state.history[:-4]
        if not early:
            return
        body = "\n".join(f"{r}: {t}" for r, t in early)
        msgs = [{"role": "system", "content":
                 "Summarise the conversation so far in at most 80 words, "
                 "keeping the patient's facts, the current task slots and any "
                 "promises. Return plain text."},
                {"role": "user", "content": body}]
        start = time.time()
        summary = llm_mod.chat(msgs, temperature=0.2, call_type="summary",
                               config_name=self.config_name, user=self.user,
                               session=self.state.session, turn=self.turn_index,
                               retrieved_tokens=0)
        # the summary call's own tokens are logged inside chat(); nothing extra
        self.rolling_summary = summary.strip()
        self.state.history = self.state.history[-4:]

    # ---- memory writes -------------------------------------------------
    def _extract_semantic(self, text):
        if self.mem_config not in ("hybrid_sem", "hybrid_mem"):
            return []
        facts = extraction.extract_facts(
            text, config_name=self.config_name, user=self.user,
            session=self.state.session, turn=self.turn_index)
        for f in facts:
            self.semantic.add(self.user, f["key"], f["value"],
                              self.turn_index)
        if facts:
            self.semantic.save()
        return facts

    def _add_episode(self, text, kind="episode", importance=None):
        if self.mem_config != "hybrid_mem":
            return
        imp = importance or extraction.rate_importance(
            text, kind=kind, config_name=self.config_name, user=self.user,
            session=self.state.session, turn=self.turn_index)
        self.episodic.add(self.user, text, imp, turn=self.turn_index,
                          session=self.state.session, kind=kind)
        self.episodic.save()

    def _handle_forget(self, text):
        """A forget request deletes from store, index and episodes."""
        removed = 0
        # find which key the user wants forgotten (match the value text)
        for key in ["phone", "city", "allergy", "preferred_time", "insurance",
                    "doctor", "name"]:
            if key.replace("_", " ") in text.lower() or key in text.lower():
                removed += self.semantic.forget(self.user, key)
        if removed == 0:
            # fall back: forget any record whose value appears in the text
            for r in list(self.semantic.active(self.user)):
                if str(r["value"]).lower() in text.lower():
                    removed += self.semantic.forget(self.user, r["key"])
        self.semantic.save()
        for token in ("address", "phone", "city", "allergy"):
            self.episodic.remove_mentioning(self.user, token)
        self.episodic.save()
        return removed

    # ---- state follow-up helper ---------------------------------------
    def _resolve_followup(self, text, nlu):
        """Fill only the slots mentioned, reusing the rest from state."""
        tl = text.lower()
        for wd in ("monday", "tuesday", "wednesday", "thursday", "friday",
                   "saturday", "sunday", "tomorrow", "today"):
            if wd in tl:
                self.state.slots["date"] = wd
                break
        if "and for" in tl or "what about" in tl:
            self.state.task_active = True

    # ---- NLG -----------------------------------------------------------
    def _compose(self, assembled):
        return llm_mod.chat(assembled.messages,
                            temperature=config.TEMPERATURE_OPEN,
                            call_type="chat", config_name=self.config_name,
                            user=self.user, session=self.state.session,
                            turn=self.turn_index,
                            retrieved_tokens=getattr(self, "_rtok", 0))

    def _state_note(self):
        return (f"intent={self.state.intent}; slots={self.state.slots}; "
                f"pending_confirmation={self.state.pending_confirmation}; "
                f"last_booking={self.state.last_booking}")

    def _answer(self, text, nlu, kb_hits, sem_hits, epi_hits):
        history = self._history_messages()
        self._rtok = self._retrieved_tokens(kb_hits, sem_hits, epi_hits)
        assembled = self.assembler.assemble(
            system_prompt=self.sys_skill.text,
            task_steps=self.task_skill.text,
            tools_desc=TOOLS_DESC, state_note=self._state_note(),
            history=history, kb_hits=kb_hits, sem_hits=sem_hits,
            epi_hits=epi_hits, user_message=text)
        self.prompt_tables[self.turn_index] = {
            "table": assembled.table(), "total": assembled.total_tokens,
            "window": assembled.budget}
        reply = self._compose(assembled)
        reply = (reply or "").strip()
        if not reply:
            reply = self._fallback_answer(kb_hits, sem_hits, epi_hits)
        return reply

    def _fallback_answer(self, kb_hits, sem_hits, epi_hits):
        if kb_hits:
            h = kb_hits[0]
            return f"{h.chunk['text'][:300]} Sources: [{h.chunk['chunk_id']}]"
        if sem_hits:
            r = sem_hits[0][0]
            return f"You told me {r['key']} is {r['value']}. Sources: [{r['key']}]"
        return FALLBACK

    def _clarify(self, missing, nlu):
        if "doctor" in missing:
            return ("Sure, I can book that. Which doctor would you like, or "
                    "shall I book the next available general-medicine slot with "
                    "DR-101?")
        if "date" in missing:
            return "Happy to book that. Which day suits you? Sources: [KB-BOOK]"
        if "slot" in missing:
            return ("Which time do you prefer - morning (SLOT-AM), afternoon "
                    "(SLOT-PM) or evening (SLOT-EVE)?")
        return "Could you tell me a little more so I can book the right slot?"

    # ---- main loop -----------------------------------------------------
    def respond(self, text, session="A"):
        self.turn_index += 1
        self.state.session = session
        self.state.turn = self.turn_index
        self.tools.session = session
        self.tools.turn = self.turn_index

        nlu = self.nlu.parse(text, config_name=self.config_name, user=self.user,
                             session=session, turn=self.turn_index)
        self.state.update_from_nlu(nlu)
        self._resolve_followup(text, nlu)

        special_reply = None
        if nlu.intent == "forget":
            self._handle_forget(text)
            special_reply = ("Done - I have forgotten that. I won't use it or "
                             "bring it up again.")
        elif nlu.intent == "confirm" and self.state.pending_confirmation:
            doc = self.state.slots.get("doctor", "DR-101")
            res = self.tools.book_slot(
                doc, self.state.slots.get("slot", "SLOT-AM"),
                self.state.slots.get("date", "today"),
                mode=self.state.slots.get("mode", "in_person"),
                insurance=self.state.slots.get("insurance", "self-pay"),
                fee=_FEE.get(doc, 450), confirmed=True)
            self.state.pending_confirmation = False
            if res.get("ok"):
                self.state.last_booking = res
                self._add_episode(
                    f"Booked appointment {res['ref']} with {res['doctor']} on "
                    f"{res['date']} ({res['slot']}).", importance=8)
                special_reply = (f"Confirmed. Your appointment reference is "
                                 f"{res['ref']} with {res['doctor']} on "
                                 f"{res['date']}, {res['slot']}. "
                                 f"Sources: [db.book_slot]")
            else:
                special_reply = (f"Sorry, I could not write the booking "
                                 f"({res.get('error')}). {res.get('message','')}")
        elif nlu.intent == "book":
            self.state.task_active = True
            missing = self.state.missing_slots()
            if missing:
                special_reply = self._clarify(missing, nlu)
            else:
                self.state.pending_confirmation = True
                doc = self.state.slots["doctor"]
                special_reply = (
                    f"Just to confirm: {doc} on {self.state.slots.get('date')}, "
                    f"{self.state.slots.get('slot')}, "
                    f"{self.state.slots.get('mode','in_person')}, fee "
                    f"Rs {_FEE.get(doc,450)}. Shall I confirm this booking? "
                    f"Sources: [db.get_slots]")
        elif nlu.intent == "deny":
            self.state.pending_confirmation = False

        if special_reply is not None:
            reply = special_reply
        else:
            qv = None
            if self.mem_config != "no_rag" or self.searcher is not None:
                qv = embed_one(text, config_name=self.config_name,
                               user=self.user, session=session,
                               turn=self.turn_index)
            sem_hits = self._retrieve_semantic(text, qv) if qv is not None else []
            epi_hits = self._retrieve_episodic(text, qv) if qv is not None else []
            kb_hits = self._retrieve_kb(text, query_vec=qv)
            reply = self._answer(text, nlu, kb_hits, sem_hits, epi_hits)

        self._extract_semantic(text)
        if nlu.intent in ("book", "cancel", "reschedule") or any(
                w in text.lower() for w in ("complain", "problem", "decide",
                                            "late", "waiting")):
            self._add_episode(f"Patient turn: {text}")
        self.state.history.append(("patient", text))
        self.state.history.append(("assistant", reply))
        self._maybe_summarize()
        return reply

    # ---- session end ---------------------------------------------------
    def end_session(self, session="A"):
        """Write one reflection back into the episodic stream."""
        if self.mem_config != "hybrid_mem":
            return None
        eps = [e["text"] for e in self.episodic.entries
               if e["user"] == self.user and e["session"] == session]
        if not eps:
            return None
        profile = ", ".join(f"{r['key']}={r['value']}"
                            for r in self.semantic.active(self.user)) or "none"
        text = extraction.reflect(eps, profile, config_name=self.config_name,
                                  user=self.user, session=session,
                                  turn=self.turn_index)
        self.episodic.add(self.user, f"[reflection] {text}", importance=7,
                          turn=self.turn_index, session=session, kind="reflection")
        self.episodic.save()
        return text
