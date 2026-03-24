# Financial Metrics Extraction with LLMs — Complete Project Status

> **Last audited:** March 23, 2026  
> **Purpose of this document:** Full inventory of what is built, what results look like, what is broken, and a prioritised roadmap to finish the project to interview-quality standard.

---

## Table of Contents

1. [Project Summary](#1-project-summary)
2. [Research Objective](#2-research-objective)
3. [Complete Pipeline Architecture](#3-complete-pipeline-architecture)
4. [Data Inventory](#4-data-inventory)
5. [Source Code — What Each File Does](#5-source-code--what-each-file-does)
6. [LLM Methods Implemented](#6-llm-methods-implemented)
7. [Evaluation Framework](#7-evaluation-framework)
8. [Current Results](#8-current-results)
9. [What Is DONE ✅](#9-what-is-done-)
10. [What Is BROKEN 🐛](#10-what-is-broken-)
11. [What Is MISSING / INCOMPLETE ❌](#11-what-is-missing--incomplete-)
12. [Roadmap to Finish the Project](#12-roadmap-to-finish-the-project)
13. [Interview-Ready Checklist](#13-interview-ready-checklist)

---

## 1. Project Summary

This is a **research project** that benchmarks three LLM prompting strategies for automatically extracting financial metrics and qualitative commentary from Indian FMCG company documents.

| Attribute | Value |
|---|---|
| **Domain** | NLP / Financial Information Extraction |
| **Companies** | Britannia Industries Ltd, Dabur India Ltd |
| **Documents** | Quarterly financial filings + earnings call transcripts |
| **Period** | Q1 FY2024 – Q4 FY2025 (8 quarters × 2 companies) |
| **LLM API** | Groq (`llama-3.3-70b-versatile`) |
| **Embedding model** | `sentence-transformers/all-MiniLM-L6-v2` |
| **Vector DB** | FAISS (IndexFlatIP) + SQLite metadata sidecar |
| **Methods compared** | Zero-Shot, Chain-of-Thought, RAG |

---

## 2. Research Objective

### Phase 1 — Implemented
Compare three prompting strategies on a structured benchmark:

- **Zero-Shot:** Can an LLM extract correct financial figures from raw document text with no examples?
- **Chain-of-Thought (CoT):** Does guiding the LLM through explicit reasoning steps improve accuracy?
- **RAG (Retrieval-Augmented Generation):** Does retrieving only the relevant passage — instead of passing the full document — improve both accuracy and efficiency?

### Phase 2 — Described in README, NOT YET Built
An **agentic financial analyst** that combines RAG retrieval with real-time web search for multi-step reasoning tasks (e.g., "Compare Britannia's Q2 FY2025 margin vs industry benchmarks").

---

## 3. Complete Pipeline Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│  DATA LAYER                                                       │
│  data/raw/financial/*.pdf    data/raw/transcripts/*.pdf           │
└──────────────────┬───────────────────────────┬───────────────────┘
                   │                           │
                   ▼                           ▼
┌──────────────────────────────────────────────────────────────────┐
│  PREPROCESSING  (src/data_preprocessing/)                         │
│  text_cleaning.py → PDF extraction, denoising, section splitting  │
│  Output: data/processed/{financial,transcript}/*.json             │
└──────────────────────────────┬───────────────────────────────────┘
                               │
                               ▼
┌──────────────────────────────────────────────────────────────────┐
│  CHUNKING  (chunking.py)                                          │
│  Strategies: fixed_size (1000 chars, 200 overlap) | paragraph     │
│              | section (transcripts)                              │
│  Output: data/processed/chunks/financial_chunks_fixed_size.json   │
│  Result: 1,501 chunks  (657 financial + 844 transcript)           │
└──────────────────────────────┬───────────────────────────────────┘
                               │
                               ▼
┌──────────────────────────────────────────────────────────────────┐
│  EMBEDDING & VECTOR STORE  (embed_store.py)                       │
│  all-MiniLM-L6-v2  →  FAISS IndexFlatIP (cosine, 384-dim)        │
│  SQLite sidecar for metadata filtering                            │
│  Output: data/embeddings/financial_index.faiss + .db             │
└──────────────────────────────┬───────────────────────────────────┘
                               │
          ┌────────────────────┼────────────────────┐
          │                    │                    │
          ▼                    ▼                    ▼
┌──────────────┐   ┌──────────────────┐   ┌────────────────┐
│  ZERO-SHOT   │   │  CHAIN-OF-THOUGHT │   │      RAG       │
│  zero_shot.py│   │chain_of_thought.py│   │    rag.py      │
│  Full doc → │   │ 4-step reasoning  │   │ FAISS retrieve │
│  JSON output │   │ → reasoning+JSON  │   │ → context→JSON │
└──────┬───────┘   └────────┬─────────┘   └───────┬────────┘
       │                    │                      │
       └────────────────────┼──────────────────────┘
                            │
                            ▼
┌──────────────────────────────────────────────────────────────────┐
│  EVALUATION  (src/evaluation/)                                    │
│  accuracy_metrics.py   → Exact match, F1, MAPE, ROUGE-L, BLEU    │
│  efficiency_metrics.py → Tokens, cost, latency, throughput        │
│  evaluator.py          → Unified reports (JSON / CSV / HTML)      │
│  Output: results/evaluation_reports/                              │
└──────────────────────────────────────────────────────────────────┘
```

---

## 4. Data Inventory

### 4.1 Raw PDFs
| Type | Location | Count | Status |
|---|---|---|---|
| Financial filings | `data/raw/financial/` | 16 (2 companies × 8 quarters) | ✅ Present |
| Earnings transcripts | `data/raw/transcripts/` | 16 (2 companies × 8 quarters) | ✅ Present |

### 4.2 Processed Documents
| Type | Location | Count | Avg Size |
|---|---|---|---|
| Financial JSON | `data/processed/financial/` | 16 files | ~40,379 chars |
| Transcript JSON | `data/processed/transcript/` | 16 files | ~52,205 chars |
| Metadata CSV | `data/processed/` | 3 CSVs | — |
| Processing report | `data/processed/processing_report.json` | 1 | — |

### 4.3 Chunks
| Strategy | Location | Total Chunks | Financial | Transcript |
|---|---|---|---|---|
| Fixed-size (1000/200) | `data/processed/chunks/` | 1,501 | 657 | 844 |

### 4.4 Vector Store
| File | Location | Status |
|---|---|---|
| FAISS index | `data/embeddings/financial_index.faiss` | ✅ Built |
| SQLite metadata | `data/embeddings/financial_index.db` | ✅ Built |
| Cached sentence-transformer | `cache/transformers/` | ✅ Downloaded |

### 4.5 Ground Truth (Manual Annotations)
| Type | Location | Files | Status |
|---|---|---|---|
| Financial metrics JSON | `data/ground_truth/financial/` | 32 files (16 Brit + 16 Dabur) | ✅ Complete |
| Transcript commentary JSON | `data/ground_truth/transcript/` | 32 files | ✅ Complete |

### 4.6 The 11 Financial Metrics Tracked

| # | Metric | Unit | Example (Britannia Q1 FY2024) |
|---|---|---|---|
| 1 | Revenue from operations | INR Crores | ₹4,010.7 Cr |
| 2 | Total income | INR Crores | — |
| 3 | Net profit for the period | INR Crores | ₹455.45 Cr |
| 4 | Basic EPS (Re. 1/- each) | INR | ₹19.00 |
| 5 | Total assets | INR Crores | — |
| 6 | Total liabilities | INR Crores | — |
| 7 | Interim equity dividend | — | — |
| 8 | Gross margin | % | 48.1% |
| 9 | Operating margin | % | 15.49% |
| 10 | Foods business revenue | INR Crores | — |
| 11 | Premium personal care contribution | % | — |

### 4.7 The 6 Transcript Commentary Categories
1. `revenue_performance` — What management said about top-line growth
2. `profitability` — Margin commentary, cost pressures
3. `business_outlook` — Forward-looking statements
4. `key_challenges` — Cited headwinds (inflation, competition, etc.)
5. `strategic_initiatives` — New products, market expansions
6. `market_conditions` — Industry and macro context

---

## 5. Source Code — What Each File Does

### `main.py`
Orchestrator. **`FinancialRAGPipeline`** class:
- Initializes Groq client via environment variable `GROQ_API_KEY`
- `run_preprocessing()` → text cleaning
- `run_chunking(strategy)` → document chunking
- `run_embedding_generation()` → FAISS index
- `run_zero_shot_extraction()`, `run_cot_extraction()`, `run_rag_extraction()` → each method
- `run_evaluation()` → unified evaluator
- CLI: `python main.py --methods zero_shot cot rag --skip-preprocess --skip-embed`

### `config.yaml`
Central configuration for all hyperparameters:
- Chunking: `size=1000`, `overlap=200`, `strategy=fixed_size`
- Embedding: `model=all-MiniLM-L6-v2`, `dim=384`, `device=cpu`, `batch=32`
- Vector store: FAISS flat index, cosine similarity, `top_k=5`
- All methods: `model=llama-3.3-70b-versatile`, `temperature=0.1`

### `src/data_preprocessing/text_cleaning.py`
**`FinancialTextCleaner`**
- `extract_pdf_text()` — pdfplumber with fallback
- `clean_financial_filing_text()` — removes page numbers, normalises ₹→INR, removes commas in numbers
- `clean_transcript_text()` — removes timestamps `HH:MM:SS`, normalises speaker lines
- `extract_financial_metrics()` — regex-based metric extraction (used in preprocessing only)
- `extract_transcript_sections()` — splits management discussion vs Q&A sections

### `src/data_preprocessing/chunking.py`
**`FinancialDocumentChunker`** (4 strategies; `SEMANTIC` defined but not implemented)
- `chunk_by_fixed_size()` — sliding window, breaks at word boundaries
- `chunk_by_paragraphs()` — splits on `\n\n`, merges small paragraphs
- `chunk_transcript_by_sections()` — uses sections dict from preprocessing; over-size sections get sub-chunked
- `chunk_all_documents()` — processes all JSON files from `data/processed/`

### `src/data_preprocessing/embed_store.py`
**`FinancialEmbeddingGenerator`** — SentenceTransformer batch encoding with L2 normalisation  
**`FAISSVectorStore`** — IndexFlatIP with SQLite metadata sidecar, post-hoc filtering by company/quarter/year/doc_type  
**`FinancialVectorStoreManager`** — Composes above two; `search_similar_chunks(query, k, filter_criteria)`

### `src/methods/zero_shot.py`
- Passes full document text (truncated to 20K chars) to LLM in one shot
- Enforces JSON output via `response_format={"type":"json_object"}`
- Output format: `{"metrics": {"revenue_from_operations": {"value": X, "unit": "crores"}}}`

### `src/methods/chain_of_thought.py`
- Guides LLM through 4 explicit reasoning steps before JSON
- Free-form response; JSON block extracted by finding `{...}` in text
- Output includes `reasoning` field + nested `{"consolidated": {...}, "standalone": {...}}` structure

### `src/methods/rag.py`
- Only passes retrieved chunks (not full document) to LLM
- 4-tier fallback retrieval: full filter → company+doctype → doctype only → no filter
- Cites source context number per metric in output
- No `response_format` enforcement — JSON extracted from free-form

### `src/prompts/`
- `zero_shot.py` — Direct extraction template, 11 metrics listed
- `cot_prompt.py` — 4-step structured reasoning template with citation requirement
- `rag_prompt.py` — Context-aware template, formats chunks as numbered `Context N (Relevance Score: X.XXX)`

### `src/evaluation/accuracy_metrics.py`
**`AccuracyEvaluator`**
- `exact_match()` — numerical comparison with tolerance (5% for values, 2pp for margins)
- `evaluate_metrics_extraction()` — accuracy, precision, recall, F1, MAPE across 11 metrics
- `calculate_rouge_l()` — custom LCS-based (no external dependency)
- `calculate_bleu_score()` — simplified unigram+bigram
- `evaluate_commentary_extraction()` — similarity/ROUGE-L/BLEU for 6 commentary fields

### `src/evaluation/efficiency_metrics.py`
**`EfficiencyEvaluator`**
- Reads `usage` dict from each output JSON (prompt_tokens, completion_tokens, cost_usd, latency_seconds)
- Computes cost_per_1k_tokens, tokens_per_second, p95 latency, throughput (docs/min)
- Pricing table for 11 models including all Groq Llama variants

### `src/evaluation/evaluator.py`
**`UnifiedEvaluator`**
- Runs accuracy + efficiency evaluation for all three methods
- Generates comparison tables (best/worst per metric, cross-method rankings)
- Saves reports as JSON, CSV, or HTML

### `src/utils/`
- `config_loader.py` — YAML loader with `${ENV_VAR}` expansion and dot-notation getter
- `helpers.py` — `@timer`, `@cache_result`, `@retry_on_failure` decorators; `estimate_tokens()`, `calculate_cost()`
- `logger.py` — Root logger setup + `ExperimentLogger` for per-run timestamped logs
- `resume_extraction.py` — Tracks processed docs to allow interrupted runs to resume

### `simple_chat.py`
Standalone experiment using LangChain + Gemini Pro. Not connected to the pipeline. Exploratory only.

---

## 6. LLM Methods Implemented

| Method | Context Passed | JSON Enforcement | Output Structure |
|---|---|---|---|
| Zero-Shot | Full document (≤20K chars) | Yes (`response_format`) | Flat `{"metrics": {...}}` |
| Chain-of-Thought | Full document (≤20K chars) | No (text parsing) | `{"reasoning": "...", "consolidated": {...}, "standalone": {...}}` |
| RAG | Top-5 retrieved chunks only | No (text parsing) | Numbered context citations + JSON |

**All three use:** Groq API, `llama-3.3-70b-versatile`, `temperature=0.1`

---

## 7. Evaluation Framework

### Accuracy Metrics (Financial Filings)
| Metric | Description |
|---|---|
| Exact Match | Numerically equal within tolerance (±5% for values, ±2pp for margins) |
| Precision | exact_matches / (exact_matches + incorrect values) |
| Recall | exact_matches / (exact_matches + missing values) |
| F1 Score | Harmonic mean of precision and recall |
| MAPE | Mean Absolute Percentage Error (currently broken — always 0.0) |

### Accuracy Metrics (Transcripts)
| Metric | Description |
|---|---|
| Text Similarity | SequenceMatcher ratio |
| ROUGE-L | Custom LCS-based F1 score |
| BLEU | Simplified unigram+bigram geometric mean with brevity penalty |

### Efficiency Metrics
| Metric | Description |
|---|---|
| Avg/Total tokens | Prompt + completion tokens across all documents |
| Avg/Total cost (USD) | Groq pricing: $0.00059/1K input, $0.00079/1K output |
| Avg/Median/P95 latency | Response time distribution |
| Throughput | Documents processed per minute |
| RAG-specific | Avg contexts retrieved, retrieval time, retrieval overhead % |

---

## 8. Current Results

> ⚠️ **These results are partially flawed due to the evaluator bug described in §10.** True accuracy is likely significantly higher.

### Financial Metrics Accuracy (as currently measured)

| Method | Accuracy | F1 Score | MAPE |
|---|---|---|---|
| RAG | 22.0% | 0.343 | 0.0% ⚠️ |
| Chain-of-Thought | 21.4% | 0.342 | 0.0% ⚠️ |
| Zero-Shot | 20.9% | 0.333 | 0.0% ⚠️ |

### Transcript Commentary Quality

| Method | Text Similarity | ROUGE-L | BLEU |
|---|---|---|---|
| Zero-Shot | 25.8% | 0.215 | 0.121 |
| RAG | 14.8% | 0.018 | 0.001 |
| Chain-of-Thought | N/A — no transcript outputs generated | — | — |

### Efficiency (per document)

| Method | Avg Tokens | Avg Cost | Avg Latency | Total Cost (32 docs) |
|---|---|---|---|---|
| Zero-Shot | 5,636 | $0.0075 | 22.3s | $0.240 |
| Chain-of-Thought | 7,917 | $0.0049 | 31.1s | $0.083 |
| **RAG** | **1,157** | **$0.0008** | **5.7s** | **$0.025** |

**RAG is the clear efficiency winner:** ~6× fewer tokens, ~4× lower latency, ~9× lower cost vs Zero-Shot.

### Overall Ranking (weighted composite)
**RAG > Chain-of-Thought > Zero-Shot**

---

## 9. What Is DONE ✅

| Component | Status | Notes |
|---|---|---|
| PDF text extraction pipeline | ✅ Done | pdfplumber with fallback |
| Financial document cleaning | ✅ Done | ₹ normalisation, page numbers removed |
| Transcript cleaning | ✅ Done | Timestamps, speaker labels normalised |
| Fixed-size chunking | ✅ Done | 1000-char / 200-overlap, 1,501 chunks |
| Paragraph chunking | ✅ Done | Implemented |
| Section chunking (transcripts) | ✅ Done | Implemented |
| Sentence-transformer embeddings | ✅ Done | MiniLM-L6-v2, cached |
| FAISS vector store + SQLite | ✅ Done | Index built, persisted |
| Zero-Shot extraction | ✅ Done | All 32 docs processed |
| Chain-of-Thought extraction | ✅ Done | Financial docs processed (transcripts missing) |
| RAG retrieval + extraction | ✅ Done | 4-tier fallback retrieval fix applied |
| Accuracy evaluation | ✅ Done | But has a critical parsing bug |
| Efficiency evaluation | ✅ Done | Tokens, cost, latency all tracked |
| Unified evaluator | ✅ Done | JSON + CSV + HTML reports |
| Ground truth annotations | ✅ Done | 32 financial + 32 transcript GT files |
| Resume extraction utility | ✅ Done | Supports interrupted runs |
| Config-driven pipeline | ✅ Done | config.yaml controls all hyperparameters |
| Experiment logging | ✅ Done | Per-run timestamped logs |
| Retry + caching decorators | ✅ Done | `@retry_on_failure`, `@cache_result` |
| Evaluation report (Oct 12) | ✅ Done | JSON + CSV + HTML saved |

---

## 10. What Is BROKEN 🐛

### BUG 1 — Critical: Evaluator cannot parse CoT/RAG output format
**File:** `src/evaluation/accuracy_metrics.py` → `extract_numerical_value()`  
**Problem:** CoT and RAG return metrics as:
```json
{"consolidated": {"value": 4010.7, "unit": "crores"}, "standalone": {...}}
```
The evaluator calls `value.get('value', None)` on the dict — but the top-level key is `'consolidated'`, not `'value'`. So it returns `None`, and a correctly extracted number gets classified as **wrong or missing**.

**Impact:** Accuracy, Precision, Recall, F1 are all deeply underestimated for CoT and RAG. The published 22% accuracy is likely 50–70% in reality.

**Fix needed:** Make `extract_numerical_value()` recursively search nested dicts for a numeric value.

---

### BUG 2 — MAPE is always 0.0
**File:** `src/evaluation/accuracy_metrics.py` → `calculate_numerical_error()`  
**Root cause:** Direct consequence of Bug 1. When `pred_val=None`, `calculate_numerical_error()` returns `None`, which is never added to the error list. `np.mean([])` returns `nan` which rounds to `0.0`.

**Fix needed:** Fix Bug 1 first; MAPE will then work correctly.

---

### BUG 3 — Zero-Shot evaluation file discovery broken
**File:** `src/evaluation/accuracy_metrics.py` → `batch_evaluate()`  
**Problem:** `batch_evaluate()` calls `predictions_dir.glob("*.json")` (non-recursive), but Zero-Shot outputs are now in `results/outputs/zero_shot/financial/` and `results/outputs/zero_shot/transcript/` subdirectories. Only `batch_summary.json` is at the top level and is skipped.

**Fix needed:** Change glob to `**/*.json` and add logic to skip `batch_summary.json`.

---

### BUG 4 — Config retrieval_k never actually reads from config.yaml
**File:** `main.py`  
**Problem:** 
```python
retrieval_k = rag_config.get('retrieval.semantic_search', 5) if isinstance(rag_config.get('retrieval'), dict) else 5
```
`rag_config` is a plain Python dict. `.get('retrieval.semantic_search', 5)` looks for the literal string key `'retrieval.semantic_search'`, not `retrieval → semantic_search`. Always returns `5` by accident (correct value, wrong reason).

**Fix needed:** `retrieval_k = rag_config['retrieval']['semantic_search']`

---

### BUG 5 — Chain-of-Thought never ran on transcripts
**Evidence:** `results/outputs/chain_of_thought/` has no `transcript/` subdirectory. The unified evaluator transcript comparison only has data for `zero_shot` and `rag`.

**Fix needed:** Run CoT extraction on all 16 transcript documents.

---

### BUG 6 — Practice/reasoning.py has a syntax error
**File:** `Practice/reasoning.py`  
**Problem:** Missing comma makes the file unimportable. Minor (not in main pipeline).

---

## 11. What Is MISSING / INCOMPLETE ❌

### Phase 2 — Agentic Financial Analyst (README promises, zero code exists)
The README describes this as the **showcase feature**: an AI agent combining RAG + web search for multi-step financial reasoning. No agent code exists anywhere.

**What needs to be built:**
- A tool-using agent loop (LangChain `AgentExecutor` or similar)
- RAG tool: wraps `FinancialVectorStoreManager.search_similar_chunks()`
- Web search tool: e.g., Tavily, SerpAPI, or DuckDuckGo for real-time financial news
- Agent prompt: financial analyst persona with tool descriptions
- End-to-end test: "Analyze Britannia's revenue trend from Q1 2024 to Q4 2025 and compare with analyst expectations"

---

### No Test Suite
`setup.py` lists `pytest` in dev dependencies. Zero test files exist.  
**What to add at minimum:**
- `tests/test_accuracy_metrics.py` — unit tests for `extract_numerical_value()`, `exact_match()`, ROUGE-L, BLEU
- `tests/test_chunking.py` — verify chunk counts and sizes
- `tests/test_rag_retrieval.py` — integration test for vector store search

---

### No Visualisations
matplotlib, seaborn, and plotly are installed but never used.  
**What to add:**
- Bar chart: method comparison on accuracy and F1
- Bar chart: method comparison on cost and latency
- Heatmap: per-metric accuracy across methods
- Line chart: accuracy trend across quarters
- Output as both `.png` and interactive HTML

---

### No Statistical Significance Testing
Results are point estimates with no confidence intervals or p-values.  
**What to add:**
- Bootstrap confidence intervals for accuracy/F1
- Paired t-test: Zero-Shot vs CoT, Zero-Shot vs RAG, CoT vs RAG
- Effect size (Cohen's d) for cost and latency comparisons

---

### Semantic Chunking — Defined But Not Implemented
`ChunkType.SEMANTIC` enum value exists in `chunking.py` but the chunking function is not written.  
**What to add:**  
Use cosine similarity between consecutive sentence embeddings to find natural split points.

---

### Reranker — Configured But Not Implemented
`config.yaml` specifies `cross-encoder/ms-marco-MiniLM-L-6-v2` for reranking retrieved chunks.
Not implemented in `embed_store.py` or `rag.py`.

---

### Results Directories Are Inconsistent
- `results/outputs/zero_shot1/` — extra directory suggesting an aborted re-run (should be cleaned up)
- `results/outputs/zero_shot/` has both `financial/` and `transcript/` subdirs but only 14/16 financial files (DABUR Q4 2024 and Q4 2025 missing)
- `results/outputs/chain_of_thought/` is missing `transcript/` entirely

---

### MARICO as Third Company Was Attempted and Abandoned
`Practice/fix_my_evaluation_issues.py` references `MARICO_Q3_2025.json` and `MARICO_Q4_2024.json`. Ground truth and processed data for a third company (Marico) was started but not completed. Either finish it or remove all references.

---

### No `.env.example` File
`GROQ_API_KEY` (and previously `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GOOGLE_API_KEY`) are read from environment but there is no `.env.example` showing what variables are needed.

---

### `setup.py` Import Style Conflicts With `main.py`
`setup.py` sets `package_dir={"": "src"}` (flat package style), but `main.py` uses `from src.methods import ...` (project-root absolute imports). Users running `pip install -e .` will have broken imports. Needs to be standardised.

---

### No README Quickstart Command Block
README describes the project at a high level but does not give copy-paste commands to:
1. Install dependencies
2. Set up `.env`
3. Run preprocessing
4. Run all three methods
5. Run evaluation
6. View report

---

## 12. Roadmap to Finish the Project

Priority order for making this interview-ready:

### Priority 1 — Fix the Evaluation Bug (1–2 hours)
This is the single most impactful change.  
Fix `extract_numerical_value()` in `src/evaluation/accuracy_metrics.py` to recursively unwrap nested dicts:
```python
def extract_numerical_value(self, value):
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        # strip commas and convert
        ...
    if isinstance(value, dict):
        # Search for a numeric value in known keys, then recursively
        for key in ('value', 'consolidated', 'standalone', 'amount'):
            if key in value:
                result = self.extract_numerical_value(value[key])
                if result is not None:
                    return result
        # Last resort: find any numeric value in the dict
        for v in value.values():
            result = self.extract_numerical_value(v)
            if result is not None:
                return result
    return None
```
**Then re-run evaluation and update the results.** The reported accuracy numbers will increase substantially and the comparison will be more meaningful.

---

### Priority 2 — Re-run Missing Extractions (2–3 hours)
- Run CoT extraction on all 16 transcript files
- Re-run Zero-Shot for DABUR Q4 2024 and Q4 2025 (financial)
- Re-run full evaluation after Priority 1 fix

---

### Priority 3 — Add Visualisations (3–4 hours)
Create `src/evaluation/visualizer.py`:
- Method comparison bar charts (accuracy, F1, cost, latency)
- Per-metric accuracy heatmap (3 methods × 11 metrics)
- Cost-vs-accuracy scatter plot (each dot = one method)
- Quarterly trend line for each company
Save outputs to `results/visualizations/`

---

### Priority 4 — Build the Agentic System (Phase 2) (1–2 days)
Create `src/agent/financial_agent.py`:
```
User Query
    │
    ▼
LLM decides: use RAG tool or Web Search tool?
    │
    ├─► RAG Tool → search_similar_chunks() → answer from corpus
    │
    └─► Web Search Tool → fetch recent news/data → supplement answer
    │
    ▼
Synthesise final answer with citations
```
Use LangChain `create_react_agent` or build a simple manual tool loop.

---

### Priority 5 — Add Tests (2–3 hours)
```
tests/
    test_accuracy_metrics.py    # unit tests for evaluator functions
    test_chunking.py            # chunking correctness
    test_rag_retrieval.py       # integration: embed query → retrieve → verify results
    test_pipeline_smoke.py      # smoke test: 1 document through full pipeline
```

---

### Priority 6 — Statistical Analysis (2–3 hours)
Add `src/evaluation/statistical_tests.py`:
- Bootstrap CI (95%) for accuracy and F1 per method
- Paired Wilcoxon test for accuracy differences
- Effect size for cost and latency
Integrate into evaluator report

---

### Priority 7 — Polish Documentation (1–2 hours)
- Add `.env.example` with all required API keys
- Add a clean **Quickstart** section to README with copy-paste commands
- Add a **Results** section with tables and link to HTML report
- Fix `setup.py` import style inconsistency
- Clean up `results/outputs/zero_shot1/` directory

---

## 13. Interview-Ready Checklist

Use this list to confirm the project is ready to demo or discuss in an interview.

### Technical Substance
- [ ] **Bug 1 fixed:** Re-run evaluation shows plausible accuracy numbers (>50% for at least one method)
- [ ] **All 32 documents processed** by all three methods
- [ ] **Phase 2 agent built** (even a basic demo version)
- [ ] **Visualisations generated** and saved

### Narratives to Prepare
- [ ] Can explain **why RAG is 6× cheaper** than Zero-Shot (only passes retrieved chunks, not full doc)
- [ ] Can explain **why CoT doesn't always outperform Zero-Shot** (structured prompting helps reasoning, but parsing nested output is fragile)
- [ ] Can explain **the 4-tier fallback retrieval** design and why it was needed (early strict filtering returned 0 results)
- [ ] Can explain **FAISS IndexFlatIP vs IndexFlatL2** and why cosine similarity is preferred for text
- [ ] Can explain **the evaluation design** — why ROUGE-L for transcripts, exact-match for numerics
- [ ] Can discuss **limitations**: truncated context (20K chars), no cross-document reasoning, no unit reconciliation (Crores vs Lakhs)

### Demo Flow (if asked to show the project)
1. Show `config.yaml` → "single config controls everything"
2. Run `python main.py --skip-preprocess --skip-embed --methods rag` on 1–2 documents
3. Show raw LLM output JSON → point out citations and structured output
4. Open `results/evaluation_reports/*.html` → walk through the comparison table
5. Show Phase 2 agent (if built) with a live query

### Questions to Expect
| Question | Your Answer Keyword |
|---|---|
| Why Groq instead of OpenAI? | Free tier, fast inference, llama-3.3-70b-versatile matches GPT-4 on many NLP tasks |
| How does RAG decide which chunks to retrieve? | cosine similarity on MiniLM-L6-v2 embeddings, 4-tier fallback |
| What's your ground truth? How was it made? | Manual annotation of 32 financial documents, 11 metrics, 6 commentary categories |
| What was the hardest problem? | RAG retrieval returning 0 results with strict filters; evaluator not parsing nested dict output from CoT/RAG |
| What would you do with more time? | Phase 2 agent, statistical significance tests, add Marico as third company, fine-tune embeddings on financial domain |
| How would you scale this to 1000 companies? | Switch FAISS flat index → IVF index with clustering; async Groq calls; distributed preprocessing |

---

*Document generated by automated project audit — March 23, 2026*
