"""Draw the architecture diagram (Task 2a) with the project's own function
names and save it to results/plots/architecture.png."""
from __future__ import annotations

import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from common import ROOT  # noqa: F401

BOXES = {
    "nlu":        (0.5, 8.0, "nlu.NLU.parse\n(rules + LLM fallback)"),
    "state":      (0.5, 6.9, "state.DialogueState\n.update_from_nlu()"),
    "dm":         (0.5, 5.8, "agent.RecallBot.respond()\ndialogue manager"),
    "tools":      (4.2, 5.8, "tools.ToolBox\nbook_slot / get_slots / search_kb"),
    "retrieval":  (7.6, 5.8, "retrieval.KBSearcher\n+ bm25.BM25 + rrf.rrf_fuse"),
    "context":    (0.5, 4.2, "context.ContextAssembler\n.assemble() token budget"),
    "nlg":        (0.5, 3.1, "llm.chat()  (NLG)"),
    "sem":        (4.2, 3.1, "semantic_memory\nSemanticMemory\n(external JSONL+vector)"),
    "epi":        (6.4, 3.1, "episodic_memory\nEpisodicMemory\n(external JSONL+vector)"),
    "proc":       (8.6, 3.1, "skills.load_system_prompt()\n(procedural, files)"),
    "logger":     (0.5, 1.7, "logger.log_call() -> logs/calls.jsonl"),
    "db":         (4.2, 1.7, "db.book_slot (SQLite)\nconfirm gate confirmed=True"),
}
EDGES = [("nlu", "state"), ("state", "dm"), ("dm", "tools"),
         ("tools", "retrieval"), ("dm", "context"), ("context", "nlg"),
         ("dm", "sem"), ("dm", "epi"), ("context", "proc"),
         ("tools", "db"), ("dm", "logger"), ("nlg", "logger")]


def main():
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.axis("off")
    pos = {}
    for k, (x, y, label) in BOXES.items():
        w, h = 2.6, 0.95
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05",
                                    fc="#eaf1fb", ec="#3b6ea5"))
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=6.6)
        pos[k] = (x + w / 2, y + h / 2, w, h)
    for a, b in EDGES:
        xa, ya, wa, ha = pos[a]
        xb, yb, wb, hb = pos[b]
        ar = FancyArrowPatch((xa, ya - ha / 2), (xb, yb + hb / 2),
                             arrowstyle="-|>", mutation_scale=8, color="#555")
        ax.add_patch(ar)
    ax.set_xlim(0, 11.6)
    ax.set_ylim(1.4, 9.2)
    ax.set_title("RecallBot V11 architecture (own function names)", fontsize=10)
    out = ROOT / "results" / "plots" / "architecture.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out, dpi=130)
    print("wrote", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
