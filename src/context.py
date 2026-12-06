"""Context assembly and the token budget (Task 3e).

Builds the prompt for one turn under the variant's context window (8192
tokens), recording the measured token count of each part together with its
memory type and whether it is model-native or external.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from . import config
from .tokenize import count_tokens, truncate_to_tokens


@dataclass
class Part:
    name: str
    text: str
    tokens: int
    memory_type: str
    home: str          # "model-native" or "external"
    cited: list = field(default_factory=list)


@dataclass
class Assembled:
    parts: list
    messages: list
    total_tokens: int
    budget: int

    def table(self) -> list[dict]:
        return [{"part": p.name, "tokens": p.tokens,
                 "memory_type": p.memory_type, "home": p.home,
                 "citations": p.cited} for p in self.parts]


class ContextAssembler:
    def __init__(self, window: int = None):
        self.window = window or config.CONTEXT_WINDOW
        self.reply_headroom = int(self.window * config.BUDGET["reply_headroom"])

    def _cap(self, tokens_allowed: int) -> int:
        return max(0, min(tokens_allowed, self.window))

    def assemble(self, *, system_prompt, task_steps, history, kb_hits,
                 sem_hits, epi_hits, user_message, tools_desc="",
                 state_note="") -> Assembled:
        parts: list[Part] = []

        def add(name, text, mtype, home, cited=None):
            parts.append(Part(name, text, count_tokens(text), mtype, home,
                              cited or []))

        add("system + instructions", system_prompt, "procedural", "external")
        add("task step list", task_steps, "procedural", "external")
        if tools_desc:
            add("tools", tools_desc, "procedural", "external")
        if state_note:
            add("current task / dialogue state", state_note, "short-term",
                "model-native")

        # long-term memory (external), subject to budget
        sem_budget = self._cap(int(self.window * config.BUDGET["semantic"]))
        sem_text, sem_used = self._join_limited(sem_hits)
        add("long-term memory: semantic", sem_text, "semantic", "external",
            [r.get("key") for r, _ in sem_hits])

        epi_budget = self._cap(int(self.window * config.BUDGET["episodic"]))
        epi_text, _ = self._join_limited(epi_hits)
        add("long-term memory: episodic", epi_text, "episodic", "external",
            [f"ep{e.get('turn')}" for e, _, _ in epi_hits])

        # conversation history (short-term, model-native)
        hist_budget = self._cap(int(self.window * config.BUDGET["history"]))
        hist_text = self._history_text(history, hist_budget)
        add("conversation history", hist_text, "short-term", "model-native")

        # retrieved knowledge (external)
        kb_budget = self._cap(int(self.window * config.BUDGET["kb"]))
        kb_text, kb_used = self._kb_text(kb_hits, kb_budget)
        add("retrieved knowledge", kb_text, "semantic (domain)", "external",
            [h.chunk["chunk_id"] for h in kb_hits])

        add("current user turn", user_message, "short-term", "model-native")

        messages = self._to_messages(parts)
        total = sum(p.tokens for p in parts)
        # total = min(total, self.window - self.reply_headroom)
        return Assembled(parts, messages, total, self.window)

    # ------------------------------------------------------------------ #
    @staticmethod
    def _join_limited(items) -> tuple[str, int]:
        lines = []
        used = 0
        for it in items:
            if isinstance(it, tuple) and len(it) == 3:   # episodic (entry,score,parts)
                e = it[0]
                line = f"- [{e.get('kind','episode')} turn {e.get('turn')}] {e['text']}"
            elif isinstance(it, tuple):
                r = it[0]
                line = f"- [{r['key']}] {r['value']}"
            else:
                line = str(it)
            lines.append(line)
            used += count_tokens(line)
        return ("\n".join(lines) if lines else "(none)"), used

    @staticmethod
    def _kb_text(hits, budget: int) -> tuple[str, int]:
        out = []
        used = 0
        for h in hits:
            block = (f"[{h.chunk['chunk_id']}] ({h.chunk['title']} "
                     f"v{h.chunk['version']}, {h.chunk['status']}) {h.chunk['text']}")
            t = count_tokens(block)
            if used + t > budget and out:
                break
            out.append(block)
            used += t
        return ("\n\n".join(out) if out else "(none)"), used

    @staticmethod
    def _history_text(history, budget: int) -> str:
        lines = list(history)
        kept = []
        used = 0
        for role, text in reversed(lines):
            t = count_tokens(text)
            if used + t > budget:
                break
            kept.append((role, text))
            used += t
        kept.reverse()
        return "\n".join(f"{r}: {t}" for r, t in kept) if kept else "(none)"

    @staticmethod
    def _to_messages(parts) -> list:
        sys_text = ""
        user_text = ""
        for p in parts:
            if p.name in ("system + instructions", "task step list", "tools"):
                sys_text += "\n\n" + p.text
            else:
                user_text += f"\n\n## {p.name}\n{p.text}"
        return [{"role": "system", "content": sys_text.strip()},
                {"role": "user", "content": user_text.strip()}]
