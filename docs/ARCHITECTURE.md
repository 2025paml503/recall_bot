# RecallBot architecture (V11)

```
                 +----------------------------- one turn ------------------------------+
                 |                                                                    |
 user text  -->  nlu.NLU.parse  --> state.DialogueState.update_from_nlu  -->  agent.RecallBot.respond
                 |  (rules + LLM JSON fallback)        (slot tracker)                |
                 |                                                                    |
                 |      +--------------------- dialogue manager ------------------+   |
                 |      |  forget   -> semantic_memory.forget + episodic_memory    |   |
                 |      |              .remove_mentioning                          |   |
                 |      |  book     -> slot filling -> confirm gate ->             |   |
                 |      |              tools.ToolBox.book_slot(confirmed=True)     |   |
                 |      |  ask_kb   -> tools.ToolBox.search_kb                     |   |
                 |      +----------------------------------------------------------+  |
                 |                                                                    |
                 |   retrieval.KBSearcher:  embed (dense)  +  bm25.BM25  --rrf-->     |
                 |                          rrf.rrf_fuse (k=60)                       |
                 |                                                                    |
                 |   context.ContextAssembler (token budget, 8192)                    |
                 |   llm.chat  (NLG)                                                  |
                 |                                                                    |
                 |   writes: extraction.extract_facts -> semantic_memory              |
                 |           extraction.rate_importance -> episodic_memory            |
                 |           extraction.reflect (end of session) -> episodic_memory   |
                 |   logger.log_call  (every LLM / embed / tool call)                 |
                 +--------------------------------------------------------------------+
```

## Modules

| Module | Responsibility |
|---|---|
| `config` | variant V11 values, paths, decoding, budgets |
| `tokenize` | tiktoken cl100k_base counting + truncation |
| `logger` | one JSONL line per call (`logs/calls.jsonl`) |
| `llm` | Ollama chat client, JSON mode, disk cache, logging |
| `embed` | Ollama embedding client, cosine helpers |
| `kb` | load markdown documents + metadata (old/new versions) |
| `chunker` | token-counted chunks with 15% overlap |
| `bm25` | own Okapi BM25 (reproduces the CS4 worked example) |
| `rrf` | own Reciprocal Rank Fusion (CS4 ranking) |
| `vector_store` | NumPy flat + FAISS HNSW with metadata |
| `retrieval` | `KBSearcher`: dense, BM25, hybrid (+ superseded down-rank) |
| `semantic_memory` | keyed fact notebook: add / update / forget |
| `episodic_memory` | memory stream: recency + importance + relevance, reflection |
| `extraction` | LLM fact extraction, importance rating, reflection |
| `nlu` | intent + entity rules with an LLM fallback |
| `state` | dialogue state tracker (slots, confirmation, history) |
| `db` | SQLite diary (slots read, appointments write) |
| `tools` | `search_kb`, `get_slots`, `get_appointments`, `book_slot` |
| `context` | context assembly under the token budget |
| `skills` | procedural memory loaded from `skills/` at run time |
| `agent` | the dialogue manager that ties it together |
| `judge` | LLM-as-judge for probes and the CS1 rubric |

## Memory homes (CS5)

| Memory | Holds | Home |
|---|---|---|
| Short-term | recent turns + dialogue state | model-native (prompt); `full`/`trim`/`summary` |
| Semantic | user facts as keyed records | external JSONL + vector index |
| Episodic | time-stamped events + reflections | external JSONL + vector index |
| Procedural | system prompt + booking step list | external files in `skills/` |
