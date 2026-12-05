"""Tests for the token-budgeted context assembler and the state tracker."""
from __future__ import annotations

from src.context import ContextAssembler
from src.state import DialogueState


class _Hit:
    def __init__(self, chunk_id, text, status="active"):
        self.chunk = {"chunk_id": chunk_id, "title": "Doc", "version": "2026",
                      "status": status, "text": text}


def test_context_fits_the_window():
    asm = ContextAssembler(window=8192)
    kb = [_Hit(f"KB-X#{i}", "word " * 200) for i in range(10)]
    sem = [({"key": "city", "value": "Pune"}, 0.9)]
    epi = [({"kind": "episode", "turn": 12, "text": "booked"}, 0.5, {})]
    a = asm.assemble(system_prompt="sys " * 50, task_steps="steps " * 30,
                     tools_desc="tools", state_note="state",
                     history=[("patient", "hi")], kb_hits=kb, sem_hits=sem,
                     epi_hits=epi, user_message="what is the fee?")
    assert a.total_tokens <= a.budget - asm.reply_headroom
    names = [p.name for p in a.parts]
    assert "system + instructions" in names
    assert "retrieved knowledge" in names


def test_context_cites_ids():
    asm = ContextAssembler()
    a = asm.assemble(system_prompt="s", task_steps="t", tools_desc="",
                     state_note="", history=[],
                     kb_hits=[_Hit("KB-REF-2026#1", "12 hours")],
                     sem_hits=[], epi_hits=[], user_message="refund window?")
    kb_part = [p for p in a.parts if p.name == "retrieved knowledge"][0]
    assert "KB-REF-2026#1" in kb_part.cited


def test_state_missing_slots_and_fill():
    st = DialogueState(user="U1")
    assert set(st.missing_slots()) == {"doctor", "slot", "date"}
    st.fill(doctor="DR-101", date="saturday")
    assert st.missing_slots() == ["slot"]
    st.fill(slot="SLOT-AM")
    assert st.missing_slots() == []
    st.pending_confirmation = True
    assert st.to_dict()["pending_confirmation"] is True
