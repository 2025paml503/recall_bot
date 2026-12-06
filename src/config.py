"""Central configuration for RecallBot.

Every variant-specific value lives here so the rest of the code is generic.
Variant V11 (DEEPAK GARG): clinic appointment desk, twist C (codes and IDs),
window k = 5 turns, context window = 8192 tokens, scale = 25000 daily users.
"""
from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------- #
# Variant allocation (Table 5) -- do not swap.
# --------------------------------------------------------------------------- #
VARIANT = "V11"
STUDENT_NAME = "DEEPAK GARG"
DOMAIN = "Clinic appointment desk"
TWIST = "C"                     # C. Codes and IDs
WINDOW_K = 5                    # turns kept by the trimming strategy
CONTEXT_WINDOW = 8192          # tokens the token budget must respect
DAILY_USERS = 25000            # scale used in Task 5

# --------------------------------------------------------------------------- #
# Models (single chat model + embedding model used for every configuration).
# --------------------------------------------------------------------------- #
def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


OLLAMA_HOST = _env("OLLAMA_HOST", "http://localhost:11434")
CHAT_MODEL = _env("RECALLBOT_CHAT_MODEL", "llama3.2:latest")
EMBED_MODEL = _env("RECALLBOT_EMBED_MODEL", "embeddinggemma:latest")
EMBED_DIM = int(_env("RECALLBOT_EMBED_DIM", "768"))
EMBED_POOLING = "mean"          # Ollama's /api/embed returns one pooled vector.

# Decoding settings.
#  - task turns (slot filling, DB write, JSON extraction) are deterministic
#    (greedy, temperature 0) because we need reproducible, schema-valid output.
#  - open turns (small talk, explanations) use a mildly higher temperature so
#    the assistant does not sound robotic.
TEMPERATURE_TASK = 0.0
TEMPERATURE_OPEN = 0.3
TOP_P = 0.9
MAX_NEW_TOKENS = 56      # answers are 1-2 short sentences; bounds latency

# --------------------------------------------------------------------------- #
# Filesystem layout.
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
KB_DIR = DATA_DIR / "kb"
SKILLS_DIR = ROOT / "skills"
DB_DIR = ROOT / "db"
INDEX_DIR = ROOT / "index"
MEMORY_DIR = ROOT / "memory"
LOG_DIR = ROOT / "logs"
RESULTS_DIR = ROOT / "results"
PLOTS_DIR = RESULTS_DIR / "plots"
CACHE_DIR = ROOT / ".cache"

DB_PATH = DB_DIR / "clinic.db"
CALL_LOG = LOG_DIR / "calls.jsonl"
PROBE_RESULTS = RESULTS_DIR / "probe_results.csv"
HIT_RATE = RESULTS_DIR / "hit_rate.csv"

for _d in (DATA_DIR, KB_DIR, SKILLS_DIR, DB_DIR, INDEX_DIR, MEMORY_DIR,
           LOG_DIR, RESULTS_DIR, PLOTS_DIR, CACHE_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- #
# Retrieval / chunking defaults.
# --------------------------------------------------------------------------- #
CHUNK_SIZES = [128, 256]        # two chunk sizes for Task 3(a)/(b)
CHUNK_OVERLAP_FRAC = 0.15       # 15% overlap (between 10% and 20%)
RRF_K = 60                      # RRF constant used by the CS4 example
DENSE_TOP_K = 5
BM25_TOP_K = 5
DEFAULT_TOP_K = 3               # chunks placed in the prompt per turn
SEM_TOP_K = 3
EPI_TOP_K = 2

# Episodic scoring weights (recency, importance, relevance) - see CS5.
EPISODIC_WEIGHTS = {"recency": 0.3, "importance": 0.4, "relevance": 0.3}
EPISODIC_WEIGHTS_ALT = {"recency": 0.5, "importance": 0.2, "relevance": 0.3}
RECENCY_DECAY = 0.99            # per-hour exponential decay

# Token budget shares for one turn (fractions of the context window).
BUDGET = {
    "system": 0.10,
    "skills": 0.06,
    "history": 0.22,
    "kb": 0.30,
    "semantic": 0.12,
    "episodic": 0.12,
    "reply_headroom": 0.08,
}
