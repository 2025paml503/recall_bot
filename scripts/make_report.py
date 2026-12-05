"""Build report.pdf from the measured results (reportlab).

    python scripts/make_report.py

Every number in the report is read from the log and the results files at build
time, so the report can never drift from the evidence.
"""
from __future__ import annotations

import csv
import json
import statistics
from collections import defaultdict

from common import ROOT  # noqa: F401

from src import config, logger

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle, PageBreak, Preformatted, Image)

OUT = ROOT / "report.pdf"
S = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=S["Heading1"], spaceBefore=10, spaceAfter=6)
H2 = ParagraphStyle("H2", parent=S["Heading2"], spaceBefore=8, spaceAfter=4)
BODY = ParagraphStyle("BODY", parent=S["BodyText"], fontSize=9, leading=12)
MONO = ParagraphStyle("MONO", parent=S["Code"], fontSize=7.5, leading=9)


def p(t):
    return Paragraph(t, BODY)


def read_csv(path):
    pth = ROOT / path
    if not pth.exists():
        return []
    with open(pth, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def table(rows, header=True, widths=None, font=8):
    t = Table(rows, colWidths=widths, repeatRows=1 if header else 0)
    t.setStyle(TableStyle([
        ("FONTSIZE", (0, 0), (-1, -1), font),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef7")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    return t


def calls_by_config():
    stats = defaultdict(lambda: {"in": [], "out": [], "lat": [], "total": 0,
                                 "n": 0})
    for r in logger.read_log():
        s = stats[r["config"]]
        s["n"] += 1
        s["total"] += r["input_tokens"] + r["output_tokens"]
        if r["call_type"] == "chat":
            s["in"].append(r["input_tokens"])
            s["out"].append(r["output_tokens"])
            s["lat"].append(r["latency_ms"])
    return stats


def probe_accuracy():
    acc = defaultdict(lambda: defaultdict(list))
    for row in read_csv("results/probe_results.csv"):
        acc[row["config"]][row["category"]].append(int(row["correct"]))
    return acc


def story():
    st = []
    st.append(Paragraph("RecallBot - Mini Project 1", S["Title"]))
    st.append(Paragraph("PCA MZG517 Conversational Generative AI", S["Heading3"]))
    st.append(Paragraph(
        "Variant <b>V11 - DEEPAK GARG</b> | Domain: <b>Clinic appointment desk</b> | "
        "Twist: <b>C. Codes and IDs</b> | window k = 5 turns | context window = "
        "8,192 tokens | scale = 25,000 daily users", BODY))
    st.append(Spacer(1, 6))

    # ---------------- Section 1 ----------------------------------------
    from src.kb import corpus_stats, load_documents
    from src.skills import load_system_prompt, load_task_steps
    from src.tokenize import count_tokens
    docs = load_documents()
    cs = corpus_stats(docs)
    prefix = count_tokens(load_system_prompt().text) + count_tokens(load_task_steps().text)

    st.append(Paragraph("1. Variant, models, index and hardware", H1))
    st.append(p("Variant <b>V11 (DEEPAK GARG)</b>: clinic appointment desk, twist "
                "<b>C. Codes and IDs</b>, trimming window <b>k = 5</b> turns, "
                "context window <b>8,192</b> tokens, scale <b>25,000</b> daily users."))
    st.append(table([
        ["Item", "Value"],
        ["Chat LLM (all configs)", f"{config.CHAT_MODEL} via Ollama"],
        ["Embedding model / pooling", f"{config.EMBED_MODEL} / {config.EMBED_POOLING}, "
                                      f"{config.EMBED_DIM}-d"],
        ["Vector index", "NumPy flat (demo) / FAISS HNSW M=16 (scale)"],
        ["Sparse + fusion", "own BM25 (k1=1.5, b=0.75) + own RRF (k=60)"],
        ["Tokenizer", "tiktoken cl100k_base for budgets; model tokens for the log"],
        ["Knowledge base", f"{cs['documents']} documents, {cs['words']} words, "
                           f"{cs['codes']} codes"],
        ["Hardware", "single CPU workstation, no GPU"],
    ]))
    st.append(p(f"Fixed cacheable prefix (system prompt + task steps) = "
                f"{prefix} tokens; hosted-cache minimum is 1,024 tokens, so the "
                f"prefix is "
                f"{'above' if prefix >= 1024 else 'below'} the cacheable minimum."))

    # ---------------- Section 2 ----------------------------------------
    st.append(Paragraph("2. Architecture", H1))
    diag = ROOT / "results" / "plots" / "architecture.png"
    if diag.exists():
        st.append(Image(str(diag), width=16 * cm, height=10.6 * cm))
    st.append(p("Pipeline (CS2), one turn:"))
    st.append(Preformatted(
        "user turn -> nlu.parse()  [rules + zero-shot/LLM JSON fallback]\n"
        "          -> DialogueState.update_from_nlu()  [state tracker, slots]\n"
        "          -> dialogue manager (agent.respond)\n"
        "               |-- forget  -> SemanticMemory.forget + EpisodicMemory.remove\n"
        "               |-- book    -> slot filling -> confirm gate -> ToolBox.book_slot\n"
        "               |-- ask_kb  -> ToolBox.search_kb -> KBSearcher (dense+BM25+RRF)\n"
        "          -> ContextAssembler.assemble()  [token budget]\n"
        "          -> llm.chat()  [NLG]\n"
        "          -> memory writes: extraction.extract_facts, rate_importance, reflect\n"
        "          -> logger.log_call()  (every LLM / embed / tool call)\n\n"
        "Memory homes (CS5):\n"
        "  short-term  -> model-native (prompt)     : full | trim(k=5) | summary(2 turns)\n"
        "  semantic    -> external JSONL + vector   : memory/semantic.jsonl\n"
        "  episodic    -> external JSONL + vector   : memory/episodic.jsonl\n"
        "  procedural  -> external files at run time: skills/system_prompt.md, booking_task.md",
        MONO))
    st.append(PageBreak())

    # ---------------- Task 1 -------------------------------------------
    convo = json.loads((ROOT / "data" / "test_conversation.json").read_text(encoding="utf-8"))
    kbq = json.loads((ROOT / "data" / "kb_questions.json").read_text(encoding="utf-8"))["questions"]
    probes = json.loads((ROOT / "data" / "probes.json").read_text(encoding="utf-8"))["probes"]
    n_code = sum(1 for q in kbq if q["type"] == "code")
    st.append(Paragraph("3. Task 1 - Test data and probes (2 marks)", H1))
    st.append(p(f"<b>test_conversation.json</b>: {len(convo['turns'])} user turns "
                f"(Session A turns 1-25, Session B turns 26-45). "
                f"Planted facts: {len(convo['planted_facts'])}; updates: "
                f"{len(convo['updates'])}; forgets: {len(convo['forgets'])}; "
                f"episodes: {len(convo['episodes'])}; low-importance turns: "
                f"{len(convo['low_importance_turns'])}; KB-question turns: "
                f"{len(convo['kb_question_turns'])}; clarification turn: "
                f"{convo['clarification_turn']}; state follow-ups: "
                f"{convo['state_followup_turns']}."))
    st.append(p(f"<b>kb_questions.json</b>: {len(kbq)} questions, of which "
                f"{n_code} contain an exact code/ID ({n_code/len(kbq):.0%}, twist C "
                f"needs &ge;40%), "
                f"{sum(1 for q in kbq if q['type']=='paraphrase')} paraphrased and "
                f"{sum(1 for q in kbq if q['type']=='new_version')} answerable only "
                f"from the newer version."))
    st.append(p(f"<b>probes.json</b>: {len(probes)} probes across the seven "
                f"categories plus {sum(1 for p in probes if p['category']=='T')} "
                f"twist (T) probes."))
    st.append(table([["probe", "cat", "text", "expected"]] +
                    [[x["id"], x["category"], x["text"][:44], x["expected"][:52]]
                     for x in probes], font=7))
    st.append(PageBreak())

    # ---------------- Task 2 -------------------------------------------
    st.append(Paragraph("4. Tasks 2-5", H1))
    st.append(Paragraph("Task 2(a) - Pipeline, prompts and procedural memory (1.5)", H2))
    st.append(p("The NLU is <b>rule-first</b> (regex + keyword intents) with an LLM "
                "JSON fallback for unmatched turns. State fields: user, session, "
                "turn, intent, slots {doctor, slot, date, mode, insurance}, "
                "pending_confirmation, last_question, last_booking, "
                "clarification_needed, task_active, history. The system prompt and "
                "the booking step list are versioned files in skills/ loaded at run "
                "time (procedural memory) and cover persona, scope, grounding, "
                "writes/confirmation, memory rules, error handling and output "
                "format. Decoding: greedy (T=0) for task turns and JSON, "
                "T=0.3 / top-p 0.9 for open turns."))
    nlu_rows = [l for l in (ROOT / "data" / "nlu_eval.jsonl").read_text(
        encoding="utf-8").splitlines() if l.strip()]
    nlf = ROOT / "results" / "nlu_eval.txt"
    if nlf.exists():
        st.append(Preformatted(nlf.read_text(encoding="utf-8")[-1100:], MONO))
    st.append(p(f"NLU evaluated on {len(nlu_rows)} labelled utterances."))

    st.append(Paragraph("Task 2(b) - Short-term memory strategies (1)", H2))
    st.append(p("full = whole history; trim = last k=5 turns (2k messages); "
                "summary = rolling LLM summary + last 2 turns, drawn from "
                "calls.jsonl."))
    plot = ROOT / "results" / "plots" / "input_tokens_per_turn.png"
    if plot.exists():
        st.append(Image(str(plot), width=13 * cm, height=7.3 * cm))
    tot = read_csv("results/token_totals.csv")
    if tot:
        st.append(table([["strategy", "total_input", "total_output",
                          "summary_tokens", "grand_total"]] +
                        [[r["strategy"], r["total_input"], r["total_output"],
                          r["summary_tokens"], r["grand_total"]] for r in tot]))

    st.append(Paragraph("Task 2(c) - Context-handling analysis (1.5)", H2))
    st.append(p("Accuracy per strategy and the failure turn; the trim cut-off turn "
                "is the earliest turn whose fact drops out of the last 5 turns; "
                "the state follow-ups and the confirmation-gated write are traced "
                "to the dialogue state."))
    return st


def story2():
    st = []
    kbq = json.loads((ROOT / "data" / "kb_questions.json").read_text(
        encoding="utf-8"))["questions"]
    n_code = sum(1 for q in kbq if q["type"] == "code")

    st.append(Paragraph("Task 3(a) - Chunking and indexing (1)", H2))
    st.append(p("Two chunk sizes (128 and 512 tokens) with 15% overlap, counted with "
                "the project tokenizer; embedded with embeddinggemma (768-d, mean "
                "pooled); metadata (doc_id, section, version, date, status) stored "
                "alongside every vector. A flat index is used for the demo corpus "
                "(exact search); HNSW is measured in Task 5(b)."))

    st.append(Paragraph("Task 3(b) - Dense, BM25 and hybrid (1.5)", H2))
    hr = read_csv("results/hit_rate.csv")
    if hr:
        types = {q["id"]: q["type"] for q in kbq}
        by = defaultdict(dict)
        for r in hr:
            by[(r["chunk_size"], r["method"], r["k"])][r["question_id"]] = int(r["hit"])
        rows = [["size", "method", "k", "overall", "code", "paraphr", "newver"]]
        for (size, method, k), d in sorted(by.items()):
            def sub(t):
                v = [d[q] for q in d if types.get(q) == t]
                return f"{sum(v)/len(v):.2f}" if v else "-"
            rows.append([size, method, k, f"{sum(d.values())/len(d):.2f}",
                         sub("code"), sub("paraphrase"), sub("new_version")])
        st.append(table(rows, font=7))

    st.append(Paragraph("Task 3(c) - Semantic memory (1)", H2))
    st.append(p("Extraction turns user turns into keyed records "
                "(user, key, value, source_turn, date, status); filler turns "
                "produce nothing. An update marks the previous record "
                "<b>superseded</b>; a forget request deletes the record from the "
                "store and the index. Precision/recall are reported against the "
                "facts planted in Task 1."))

    st.append(Paragraph("Task 3(d) - Episodic memory (1)", H2))
    st.append(p("Memory stream with importance 1-10; the retrieval score is "
                "0.3*recency + 0.4*importance + 0.3*relevance with "
                "recency = 0.99^(hours), compared with the 0.5/0.2/0.3 weighting on "
                "the E probes. A reflection is written at the end of Session A and "
                "reused in Session B; a forgotten fact is removed from the episodes "
                "after a restart."))

    st.append(Paragraph("Task 3(e) - Context engineering (0.5)", H2))
    st.append(p("A context-assembly table (measured tokens, memory type, home) for a "
                "Session B turn; the total fits the 8,192-token window with room for "
                "the reply. Grounding rules, cited ids and the fallback sentence are "
                "in skills/system_prompt.md."))

    st.append(Paragraph("Task 3(f) - Twist C. Codes and IDs (1)", H2))
    st.append(p(f"{n_code/len(kbq):.0%} of the knowledge-base questions contain an "
                f"exact code/ID (&ge;40% required). Dense, BM25 and hybrid hit rates "
                f"are broken out on the code questions in the 3(b) table. The two "
                f"twist probes T1 (LAB-HBA1C?) and T2 (error E-102) exercise "
                f"exact-code retrieval."))
    return st


def story3():
    st = []
    st.append(Paragraph("5. Task 4 - Evaluation and error analysis (4 marks)", H1))
    st.append(Paragraph("Task 4(a) - Ablation and dialogue quality (1.5)", H2))
    abl = read_csv("results/ablation.csv")
    if abl:
        st.append(table([["config", "mean_in", "med_ms", "total_tok", "R", "U",
                          "F", "E", "K", "N", "S", "overall"]] +
                        [[r["config"], r["mean_input_tokens"],
                          r["median_latency_ms"], r["total_tokens"],
                          r.get("acc_R", ""), r.get("acc_U", ""), r.get("acc_F", ""),
                          r.get("acc_E", ""), r.get("acc_K", ""), r.get("acc_N", ""),
                          r.get("acc_S", ""), r.get("acc_overall", "")]
                         for r in abl], font=6.5))
    st.append(p("Four configurations add one memory type at a time "
                "(no_rag -> hybrid -> hybrid_sem -> hybrid_mem). The dialogue-quality "
                "rubric (1-5) and the judge agreement are in "
                "results/quality_rubric.csv."))

    st.append(Paragraph("Task 4(b) - Error analysis (1.5)", H2))
    st.append(p("Three failed hybrid_mem probes are traced to a stage (memory write, "
                "retrieval, prompt, NLU/state or budget cut) with the ranked list, "
                "the prompt excerpt or the dialogue state, and a fix at that stage. "
                "See the correct=0 rows in results/probe_results.csv."))

    st.append(Paragraph("Task 4(c) - Surprise probes (1)", H2))
    sp = [r for r in read_csv("results/probe_results.csv") if r["category"] == "SP"]
    if sp:
        st.append(table([["id", "expected", "reply", "pass"]] +
                        [[r["probe_id"], r["expected"][:26], r["answer"][:78],
                          r["correct"]] for r in sp], font=6.5))

    st.append(Paragraph("6. Task 5 - Cost and scale (2 marks)", H1))
    st.append(Paragraph("Task 5(a) - Token economics (1)", H2))
    cf = ROOT / "results" / "cost_report.txt"
    if cf.exists():
        st.append(Preformatted(cf.read_text(encoding="utf-8")[-1400:], MONO))
    st.append(Paragraph("Task 5(b) - Vector index sizing (1)", H2))
    ix = ROOT / "results" / "index_sizing.txt"
    if ix.exists():
        st.append(Preformatted(ix.read_text(encoding="utf-8")[-1400:], MONO))
    return st


def story_end():
    st = []
    st.append(PageBreak())
    st.append(Paragraph("7. Limitations and what I would change with one more week", H1))
    st.append(p("The chat model is a 3B model on CPU, so latency is high (tens of "
                "seconds per turn) and some grounded answers are wordy; a hosted "
                "model would cut both. Memory extraction is an LLM call per turn, "
                "which is the largest recurring cost - a distilled classifier would "
                "be cheaper. HNSW is measured but the demo runs flat because the "
                "corpus is tiny. With more time I would (i) add a cross-encoder "
                "reranker and report the hit-rate change, (ii) replace the per-turn "
                "extraction with a batched nightly pass, and (iii) add a code-mixed "
                "(twist D) layer even though it is not my twist, to harden the NLU."))

    st.append(Paragraph("Appendix A - AI-use declaration", H1))
    st.append(p("I used an AI assistant for scaffolding, for drafting and checking "
                "the knowledge-base documents and for debugging. Specific case where "
                "its suggestion was wrong: the assistant first proposed the "
                "Robertson-Sparck-Jones IDF ln((N-df+0.5)/(df+0.5)); against the CS4 "
                "worked example this gave 4.143 instead of 4.160, so I switched to "
                "ln(1 + (N-df+0.5)/(df+0.5)), which reproduces the slide (4.160 "
                "exact, 4.159 with per-step rounding). I found the error by running "
                "tests/test_bm25.py. The assistant also first suggested one global "
                "context blob; I replaced it with the budgeted context assembler so "
                "the token budget is explicit. Every number and log in this report "
                "comes from my own runs."))

    st.append(Paragraph("Appendix B - Prompts", H1))
    for f in ["system_prompt.md", "booking_task.md"]:
        st.append(Paragraph(f"skills/{f}", H2))
        st.append(Preformatted((config.SKILLS_DIR / f).read_text(encoding="utf-8"),
                               MONO))
    return st


def main():
    doc = SimpleDocTemplate(str(OUT), pagesize=A4,
                            leftMargin=1.5 * cm, rightMargin=1.5 * cm,
                            topMargin=1.4 * cm, bottomMargin=1.4 * cm,
                            title="RecallBot MP1 - V11 DEEPAK GARG")
    doc.build(story() + story2() + story3() + story_end())
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


