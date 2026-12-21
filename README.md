# TraceRAG

**A zero-framework, grounded, and self-verifying Advanced RAG engine built in plain, readable Python.**

No LangChain. No LlamaIndex. No black-box abstractions. Every step—from stitching broken PDF tables back together to catching unsupported claims—is written as small, readable modules you can actually open, read top-to-bottom, and understand.

---

## Why I Built TraceRAG

Most beginner "Chat with your PDF" projects follow the same recipe: dump raw PDF text, slice it every 500 characters, embed it into a vector database, grab the top 4 chunks, and ask an LLM to answer.

That works fine on a blog post. It **breaks badly** on real handbooks, contracts, or policies:

- **Tables get shredded.** Multi-line wrapped rows split across chunks, so column headers lose their values.
- **Exact codes get missed.** Vector search understands *vibes*, not IDs like `ERR-PAY-302` or `AYX-CL-2026-014`.
- **Old rules silently beat new amendments.** A 2024 policy chunk can look semantically closer than a tiny 2026 override row in Appendix A (`AMD-2026-XX`).
- **Context rot & hallucinations.** Dumping huge raw sections into the prompt dilutes the important line—and standard RAG rarely checks whether the final answer is actually backed by the retrieved text.

I built **TraceRAG** to fix those exact failure modes from scratch on a **free-tier stack**, and to print a live **Pipeline Trace** so you can *see* what the system retrieved, compressed, cited, and verified on every single question.

---

## How It Works (Architecture)

TraceRAG runs in two clear stages: **Ingestion** (prepare the document once) and **Query** (answer questions accurately with proof).

```mermaid
flowchart TD
    subgraph Ingest["Stage 1: Ingestion (Option 1)"]
        A["Raw File (.md / .txt / .pdf)"] --> B["Clean A4 PDF (fpdf2)"]
        B --> C["Structure-Aware Parsing\n(re-stitch wrapped table rows)"]
        C --> D["Parent-Child Chunking\n+ Contextual Header / Optional LLM Prefix"]
        D --> E["Codes & Years Metadata Tagging"]
        E --> F["advanced_chunks.jsonl\n(local parents + BM25)"]
        E --> G["Pinecone Vector DB\n(384-dim cosine, namespace='advanced')"]
        F --> H["Lightweight TOC Tree\n(for PageIndex routing)"]
    end

    subgraph Query["Stage 2: Retrieval & Grounded Generation (Option 2)"]
        Q["User Question"] --> YF["Metadata Pre-Filter\n(single-year WHERE clause)"]
        YF --> RW["Query Rewrite + HyDE\n(1 LLM call)"]
        RW --> DS["Dense Search\n(Pinecone + bge-small-en-v1.5)"]
        Q --> BM["Sparse Search\n(BM25 on original query)"]
        DS --> RRF["RRF Fusion (k=60)"]
        BM --> RRF
        RRF --> CE["Cross-Encoder Reranking\n(ms-marco-MiniLM-L-6-v2)"]
        CE --> PI["PageIndex TOC Routing\n+ Auto AMD-YYYY-XX Cross-Ref"]
        PI --> CC["Batched Context Compression\n(cuts filler, tracks token % saved)"]
        CC --> GEN["4-Rule Grounded Generation\n(inline citations + Groq LLM)"]
        GEN --> VER["Self-Verification Pass\n(flags unsupported claims)"]
        VER --> OUT["Pipeline Trace + Answer + PASS/FLAGGED"]
    end
```

---

## All 11 Concepts Explained Simply

If you are learning RAG, here is what each piece does in plain English—and the exact file where you can read it:

| # | Concept | Why it matters (in plain English) | Where it lives |
| --- | --- | --- | --- |
| 1 | **Structure-Aware Parsing** | PDFs wrap long table rows onto multiple lines. TraceRAG detects table borders (`\|`), counts expected columns, and stitches broken rows back into intact tables. | [parsing.py](rag_modules/parsing.py) |
| 2 | **Parent-Child Chunking** | Small chunks are great for *searching*, but LLMs need full context to *answer*. TraceRAG searches small child chunks and hands the LLM the full parent section (or an isolated Appendix A `AMD-` override row). | [ingestion.py](rag_modules/ingestion.py) |
| 3 | **Contextual Retrieval** | A chunk like *"must be raised within 7 days"* makes no sense alone. Every chunk gets a metadata header (document, chapter, section, codes)—plus an optional Anthropic-style 1-line LLM context prefix. | [ingestion.py](rag_modules/ingestion.py) |
| 4 | **Metadata Pre-Filtering** | If you ask about *2026*, you shouldn't retrieve *2024* rules. Single-year queries apply a `WHERE` filter on **both** Pinecone and BM25 while keeping timeless `"all"` chunks safe. Comparison queries (*2025 vs 2026*) skip the filter automatically. | [helpers.py](rag_modules/helpers.py), [retrieval.py](rag_modules/retrieval.py) |
| 5 | **Query Rewrite + HyDE** | Questions sound different from answers. In one LLM call, TraceRAG rewrites follow-ups into a standalone query and generates a short hypothetical answer (*HyDE*) so dense search matches **answer-to-answer**. | [retrieval.py](rag_modules/retrieval.py) |
| 6 | **Hybrid Search + RRF** | Dense vectors catch *meaning*; BM25 catches *exact codes* like `ERR-PAY-302`. Reciprocal Rank Fusion (`1 / (60 + rank)`) merges both rankings fairly without fragile score scaling. | [retrieval.py](rag_modules/retrieval.py) |
| 7 | **Two-Pass Reranking** | Fast retrieval brings 20 candidates. A Cross-Encoder (`ms-marco-MiniLM-L-6-v2`) reads the query *together* with each candidate chunk to pick the sharpest top parents. | [retrieval.py](rag_modules/retrieval.py) |
| 8 | **PageIndex Tree Navigation** | Vector search can miss rules connected across chapters. TraceRAG lets the LLM scan a lightweight Table of Contents tree to pull multi-hop sections—and automatically fetches any `AMD-YYYY-XX` override cited inside the retrieved text. | [ingestion.py](rag_modules/ingestion.py), [retrieval.py](rag_modules/retrieval.py) |
| 9 | **Context Compression** | More tokens ≠ better answers (*Context Rot*). A single batched LLM call strips irrelevant filler and keeps only verbatim facts, formulas, dates, and table rows—logging the exact token % saved. | [retrieval.py](rag_modules/retrieval.py) |
| 10 | **Grounding, Citations & Self-Verify** | The LLM follows 4 strict rules (context-only, apply newer overrides, say *"I don't know"* when missing, cite inline). Then a second LLM pass checks every claim and number against the context and returns `PASS (Grounded)` or `FLAGGED`. | [retrieval.py](rag_modules/retrieval.py) |
| 11 | **4-Layer Surgical Memory** | Chat history doesn't belong in a vector DB. `SurgicalMemory` keeps only 4 lightweight layers: session metadata, explicit preferences, last 15 user-topic digests, and a 4-turn sliding window. It is turned **off** (`memory=None`) during evals so every question is tested cleanly. | [memory.py](rag_modules/memory.py) |

---

## Project Structure (Suggested Reading Order)

I deliberately kept the code plain—straight `for` loops, clear variable names, simple comments, no tricky one-liners—so you can read it like study notes:

```text
TraceRAG/
├── advanced_rag.py                  # Clean entry point (4-option CLI menu + re-exports)
├── rag_modules/
│   ├── __init__.py                  # Short reading-order guide
│   ├── config.py                    # 1. .env loading, lazy clients, retry-safe call_llm()
│   ├── memory.py                    # 2. 4-layer SurgicalMemory (no vector DB for chat)
│   ├── helpers.py                   # 3. Cleaning, BM25 tokens, code/year extraction, safe JSON
│   ├── parsing.py                   # 4. Raw -> clean PDF -> intact tables & prose blocks
│   ├── ingestion.py                 # 5. Parent-Child chunks, Contextual Retrieval, Pinecone, TOC
│   ├── retrieval.py                 # 6. Full retrieve -> rerank -> compress -> verify pipeline
│   └── evaluation.py                # 7. eval_qa.json runner & accuracy % table (memory=None)
├── Ayuxx_Industry_Master_Handbook_2026.md   # Sample policy handbook (tables, codes, overrides)
├── eval_qa.json                     # 16 adversarial test questions (traps, overrides, multi-hop)
├── pyproject.toml                   # Project metadata & dependencies (managed with uv)
├── uv.lock                          # Locked dependency versions
└── .env.example                     # Environment variable template
```

---

## Quickstart (Free-Tier Stack)

**Tech Stack:** Python 3.13+ · `uv` · `pypdf` · `fpdf2` · `rank-bm25` · `sentence-transformers` (`BAAI/bge-small-en-v1.5` & `cross-encoder/ms-marco-MiniLM-L-6-v2`) · Pinecone (free tier) · Groq (free tier)

### 1. Clone and install dependencies
```bash
git clone https://github.com/Ayuxxyadav/TraceRAG.git
cd TraceRAG
uv sync
```

### 2. Set up your Pinecone index
In the Pinecone dashboard, create a serverless index with:
- **Dimension:** `384` (required by `BAAI/bge-small-en-v1.5`)
- **Metric:** `cosine`

Copy the index **Host URL** (e.g. `https://your-index-host.svc.pinecone.io`).

### 3. Configure `.env`
Copy the template and add your real keys:
```bash
cp .env.example .env
```
```env
GROQ_API_KEY=your_groq_api_key_here
Model_name=llama-3.3-70b-versatile
PINECONE_API_KEY=your_pinecone_api_key_here
PINECONE_HOST=https://your-index-host.svc.pinecone.io
```

### 4. Run TraceRAG
```bash
uv run advanced_rag.py
```

You'll see a 4-option CLI menu:
1. **Ingest raw data** (`.md` / `.txt` / `.pdf` → clean PDF → `advanced_chunks.jsonl` → Pinecone `namespace="advanced"`)
2. **Ask a single question** (full pipeline + live trace + citations + self-verification)
3. **Run pure accuracy eval** (runs `eval_qa.json` with `memory=None` and prints an accuracy % table)
4. **Exit**

> First run downloads both Hugging Face models locally (~100 MB total). After that, embeddings and reranking run on your machine with zero API cost.

---

## Real Pipeline Trace Example

Asking TraceRAG: **`What is ticket code ERR-PAY-302 and its resolution timeline?`**

```text
--- Pipeline Trace ---
Year Filter     : All | Rewritten: What is ticket code ERR-PAY-302 and its resolution timeline?
Retrieval       : Dense=20 | BM25=20 | PageIndex=2 -> Compressed Chunks=2
Context Tokens  : ~2150 -> ~160 (+92.6% saved)
  [1] adv_76  | prose | RRF=0.0328 | CE= 4.328 | 4.3 Payroll Cycle, Attendance Cutoff & Disbursement (A
  [2] adv_157 | prose | RRF=0.0323 | CE= 2.075 | APPENDIX B: GLOSSARY, ESCALATION CONTACTS & QUICK FAQ

--- Answer ---
**Ticket code:** `ERR-PAY-302` – the designated error/dispute ticket for payroll issues such as
mismatched deductions, missing HRA proof credit, or incorrect LWP counts.

**Resolution timeline:**
- The ticket must be raised in the Finance Helpdesk **within 7 working days of the payslip release**.
- If the validated discrepancy is **greater than INR 2,500**, the adjustment is settled via an
  off-cycle voucher **within 5 business days**.
- For smaller deltas, the correction is applied in the **subsequent regular payroll**.

[adv_76 | 4.3 Payroll Cycle, Attendance Cutoff & Disbursement (AYX-SAL-306)]

--- Self-Verification: PASS (Grounded) ---
```

On this question (`Q2` in `eval_qa.json`), TraceRAG hit **4/4 key facts (100%)**, avoided truncation traps, cited the exact clause (`AYX-SAL-306`), passed self-verification, and cut context from **~2,150 → ~160 tokens (+92.6% saved)**.

---

## Evaluation Suite (`eval_qa.json`)

Option 3 runs **16 hand-crafted adversarial questions** against `Ayuxx_Industry_Master_Handbook_2026.md` with `memory=None` (every question tested independently). It checks:
- Exact-code lookups (`ERR-PAY-302`, clause IDs)
- Distractor traps (e.g., L0 intern vs. FTE rules)
- Amendment overrides (`Appendix A` / `AMD-2026-XX`)
- Unanswerable queries (must honestly reply *"I don't know from the provided document."*)

It prints a clean table with **Acc %**, **Verify** (`PASS` / `FLAG`), **TokSaved %**, **Latency**, and lists any missed facts or traps you want to inspect.

---

## Notes & Next Ideas

- `.env`, generated PDFs (`*.pdf`), and `advanced_chunks.jsonl` are ignored by `.gitignore`—Option 1 regenerates them cleanly whenever you ingest a document.
- Want to test your own PDF, Markdown, or TXT handbook? Pick **Option 1** and paste its path.

Built by [Ayush Yadav](https://github.com/Ayuxxyadav) while learning and building production RAG from first principles.
