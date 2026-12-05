"""Dialogue state tracker (CS2).

Holds the slots of the current task, the pending confirmation and the last
question so that follow-ups ("And for Saturday?") resolve from state rather
than from the raw history.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

REQUIRED_SLOTS = ["doctor", "slot", "date"]


@dataclass
class DialogueState:
    user: str = "U1"
    session: str = "A"
    turn: int = 0
    intent: str = "greet"
    slots: dict = field(default_factory=dict)      # task slots
    pending_confirmation: bool = False
    last_question: str = ""
    last_booking: dict | None = None
    clarification_needed: str = ""
    task_active: bool = False
    history: list = field(default_factory=list)     # [(role, text)]

    # ------------------------------------------------------------------ #
    def update_from_nlu(self, nlu):
        self.intent = nlu.intent
        for k, v in nlu.entities.items():
            if k in ("intent", "codes"):
                continue
            if v and k in ("doctor", "slot", "date", "mode", "insurance",
                           "name", "city", "allergy", "phone", "lab_code",
                           "package", "vaccine", "tc_code", "error_code"):
                if k in ("doctor", "slot", "date", "mode", "insurance"):
                    self.slots[k] = v

    def missing_slots(self) -> list[str]:
        return [s for s in REQUIRED_SLOTS if not self.slots.get(s)]

    def fill(self, **kwargs):
        for k, v in kwargs.items():
            if v:
                self.slots[k] = v

    def to_dict(self) -> dict:
        return asdict(self)
