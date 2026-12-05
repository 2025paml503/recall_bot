"""Procedural memory: versioned files in ``skills/`` loaded at run time.

The system prompt and the step list of the slot-filling task live on disk (not
hard-coded) so they can be versioned and swapped without touching the code.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from . import config


@dataclass
class Skill:
    name: str
    version: str
    text: str
    kind: str  # "system" or "task"

    def header(self) -> str:
        return f"### skill: {self.name} (v{self.version})"


def _parse(path: Path, kind: str) -> Skill:
    raw = path.read_text(encoding="utf-8")
    version = "1.0"
    lines = raw.splitlines()
    if lines and lines[0].startswith("<!--"):
        import json
        import re
        m = re.search(r"\{.*\}", lines[0])
        if m:
            version = str(json.loads(m.group(0)).get("version", "1.0"))
    return Skill(name=path.stem, version=version, text=raw, kind=kind)


def load_skill(name: str) -> Skill:
    path = config.SKILLS_DIR / f"{name}.md"
    return _parse(path, "system" if name == "system_prompt" else "task")


def load_system_prompt() -> Skill:
    return load_skill("system_prompt")


def load_task_steps() -> Skill:
    return load_skill("booking_task")


def available_skills() -> list[str]:
    return sorted(p.stem for p in config.SKILLS_DIR.glob("*.md"))
