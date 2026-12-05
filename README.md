# RecallBot - Mini Project 1 (PCA MZG517)

**Variant V11 - DEEPAK GARG**
Domain: **Clinic appointment desk**  |  Twist: **C. Codes and IDs**
Window k = **5** turns  |  Context window = **8,192** tokens  |  Scale = **25,000** daily users

RecallBot is a task-oriented clinic-desk assistant. It answers policy/FAQ
questions from a knowledge base with hybrid retrieval, books an appointment
through slot filling with a confirmation gate, and remembers a returning
patient across two sessions using four kinds of memory.

## Stack

| Purpose | Choice |
|---|---|
| Language | Python 3.10+ |
| Chat LLM | `llama3.2:latest` via Ollama (one model for every configuration) |
| Embeddings | `embeddinggemma` (768-d, server-side mean pooling) via Ollama |
| Vector index | NumPy flat + FAISS HNSW (M = 16) |
| Sparse + fusion | own BM25 and own RRF |
| Database | SQLite |
| Tokenizer | `tiktoken` cl100k_base (chunking/budget); the model's own counts for the log |
| Tests | pytest |

No LangChain/LlamaIndex/rank_bm25: BM25, RRF, the chunker, the episodic score,
the state tracker and the memory logic are all written in this repository.

## Prerequisites

```bash
# Ollama with the two models
ollama pull llama3.2:latest
ollama pull embeddinggemma
pip install -r requirements.txt
```

## Reproduce every run (from the project root)

```bash
# 0. tests (BM25 and RRF against the CS4 worked examples)
python -m pytest tests/ -q

# 1. build the knowledge-base index (both chunk sizes)
python scripts/build_index.py

# 2. run everything: Task 2 strategies, Task 4 ablation, all probes,
#    retrieval/NLU evaluation, analysis, cost and index sizing.
#    (This is long; every session is a separate process.)
python scripts/run_all.py
```

Individual steps:

```bash
python scripts/run_session.py --config hybrid_mem --history trim --session A
python scripts/run_session.py --config hybrid_mem --history trim --session B
python scripts/run_probes.py  --config hybrid_mem --which probes
python scripts/run_probes.py  --config hybrid_mem --which surprise
python scripts/eval_retrieval.py
python scripts/eval_nlu.py
python scripts/analyze.py
python scripts/cost.py
python scripts/index_sizing.py
```

## Layout

```
src/        pipeline (NLU, state, dialogue manager, tools, memory, retrieval)
skills/     system prompt + booking task step list (procedural memory)
tests/      BM25 and RRF tests (CS4 worked examples)
data/kb/    19 knowledge-base documents (old and new versions)
data/       test_conversation.json, kb_questions.json, probes.json,
            surprise_probes.json, nlu_eval.jsonl
db/         SQLite back-end (clinic.db)
index/      knowledge-base vector index (kb_128, kb_512)
memory/     semantic records + episodic stream + reflections
logs/       calls.jsonl (every LLM, embedding and tool call)
results/    probe_results.csv, hit_rate.csv, ablation.csv, plots/
```

## Configuration names

* **Task 2 short-term strategies** (full memory pipeline): `full`, `trim`, `summary`.
* **Task 4 memory configurations**: `no_rag`, `hybrid`, `hybrid_sem`, `hybrid_mem`.
* Probes run with `session = "C"` and `config = "hybrid_mem"`.

See `report.pdf` for the design, the measured numbers and the error analysis.
