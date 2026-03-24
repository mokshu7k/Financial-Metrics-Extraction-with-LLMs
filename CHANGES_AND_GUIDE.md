# Changes and Usage Guide

## Overview

This document explains the bugs found and fixed in the pipeline, and provides step-by-step instructions for running the full extraction and evaluation workflow.

---

## Bugs Fixed

### Bug 1: Evaluator Failed to Find Any Prediction Files

**Files:** `src/evaluation/accuracy_metrics.py`, `src/evaluation/efficiency_metrics.py`

**Problem:** The `batch_evaluate` method used `predictions_dir.glob("*.json")` which only searches the immediate directory. Prediction files are saved inside subdirectories (`financial/` and `transcript/`), so the evaluator found nothing and produced empty reports.

**Example:** Looking in `results/outputs/zero_shot/` would miss files like `results/outputs/zero_shot/financial/BRITANNIA_Q1_2024.json`.

**Fix:** Changed the glob pattern to `predictions_dir.glob("**/*.json")` — the double-star (`**`) makes it recursive, finding all JSON files in all subdirectories.

---

### Bug 2: RAG Retrieved Chunks from the Wrong Documents

**Files:** `src/data_preprocessing/embed_store.py`, `src/methods/rag.py`

**Problem:** The original `_retrieve_contexts` in `rag.py` sent the query to FAISS and asked for the top `k*2 = 10` results globally across all ~300+ stored chunks. Since financial documents for different companies and quarters use nearly identical language ("revenue from operations", "EBITDA margin", etc.), the top-10 semantically similar chunks would often come from the wrong company or quarter. The post-filter then discarded all of them, returning zero contexts.

**Fix — Part A (`embed_store.py`):** Added two new methods:

1. `FAISSVectorStore.search_by_document(query_embedding, company, quarter, year, document_type, k)`  
   - Queries the SQLite metadata database for chunk IDs that exactly match the given company, quarter, year, and document_type.
   - Falls back progressively if no exact match: tries company+document_type, then document_type only.
   - For the matching chunk IDs, reconstructs the stored FAISS vectors using `index.reconstruct()` and computes cosine similarity against the query embedding.
   - Returns the top-k chunks by similarity score — all guaranteed to be from the correct document.

2. `FinancialVectorStoreManager.search_chunks_for_document(query, company, quarter, year, document_type, k)`  
   - Public API that embeds the query text and calls `search_by_document`.

**Fix — Part B (`rag.py`):** Rewrote `_retrieve_contexts` with a three-strategy fallback:

- **Strategy 1 (preferred):** Call `search_chunks_for_document` — document-specific retrieval from SQLite + FAISS reconstruct.
- **Strategy 2 (fallback):** Call `search_similar_chunks` with a company + document_type metadata filter.
- **Strategy 3 (last resort):** Pure semantic search with no filter.

Each strategy is attempted in order; the first one that returns results is used.

---

### Bug 3: Wrong `retrieval_k` Value Passed to RAG Extractor

**File:** `main.py`

**Problem:** The `run_rag_extraction` method was initializing `RAGExtractor` with:
```python
retrieval_k=rag_config.get('retrieval.semantic_search', 5) if isinstance(rag_config.get('retrieval'), dict) else 5,
```
`rag_config.get('retrieval')` returns a dict (a nested config section), and `rag_config.get('retrieval.semantic_search', 5)` returns `True` (a boolean from the config) because `.semantic_search` is a boolean field — not the integer `k` value. This caused `retrieval_k=True` (interpreted as `k=1`) instead of `k=5`.

**Fix:** Changed to read the correct key directly:
```python
retrieval_k=rag_config.get('retrieval_k', 5),
```
This correctly reads `retrieval_k: 5` from the `rag_methods.rag` section of `config.yaml`.

---

## Understanding the Two Extraction Types

The pipeline processes two distinct types of documents:

| Feature | Financial Documents | Transcript Documents |
|---|---|---|
| **Source** | Quarterly financial reports (P&L, balance sheet) | Earnings call transcripts |
| **Stored in** | `data/processed/financial/` | `data/processed/transcript/` |
| **Ground truth** | `data/ground_truth/financial/` | `data/ground_truth/transcript/` |
| **Method called** | `extract_metrics()` | `extract_commentary()` |
| **Output key** | `"metrics"` | `"commentary"` |
| **Evaluated by** | Numerical accuracy (MAPE, F1) | Text similarity (ROUGE-L, BLEU, cosine) |

The `document_type` field in each document's metadata (`"financial"` or `"transcript"`) determines which extraction path is used. All three extractors (Zero-Shot, CoT, RAG) inspect this field in `batch_extract` and call the appropriate method automatically.

---

## Token Usage and Latency Tracking

Every output JSON file (e.g., `results/outputs/zero_shot/financial/BRITANNIA_Q1_2024.json`) contains a `usage` object:

```json
{
  "method": "zero_shot",
  "extraction": { ... },
  "usage": {
    "prompt_tokens": 1240,
    "completion_tokens": 380,
    "total_tokens": 1620,
    "cost_usd": 0.0012,
    "latency_seconds": 1.83
  }
}
```

RAG output files also include a `retrieval` section:

```json
{
  "retrieval": {
    "num_contexts": 5,
    "retrieval_time_seconds": 0.24,
    "top_scores": [0.91, 0.87, 0.83, 0.79, 0.74]
  }
}
```

The `EfficiencyEvaluator` in `src/evaluation/efficiency_metrics.py` reads these fields from all output files and produces aggregate statistics: average tokens per document, average cost, average latency, and (for RAG) average retrieval overhead.

---

## How to Run the Pipeline

### Prerequisites

1. Set your Groq API key as an environment variable:
   ```powershell
   $env:GROQ_API_KEY = "your_groq_api_key_here"
   ```

2. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```

### Option A: Run Everything at Once

If raw data has already been preprocessed and embeddings built:
```powershell
python main.py --run-all --skip-preprocess
```

If starting completely fresh:
```powershell
python main.py --run-all
```

### Option B: Run Step by Step

**Step 1 — Preprocess raw documents** (converts PDFs/text to cleaned JSON):
```powershell
python main.py --preprocess
```
Output: `data/processed/financial/*.json` and `data/processed/transcript/*.json`

**Step 2 — Chunk documents** (splits into overlapping text chunks for RAG):
```powershell
python main.py --chunk
```
Output: `data/processed/chunks/*.json`

**Step 3 — Build vector embeddings** (embeds chunks into FAISS index):
```powershell
python main.py --embed
```
Output: `data/embeddings/financial_index.faiss` and `data/embeddings/metadata.db`

**Step 4 — Run extraction methods:**
```powershell
# Run all three methods
python main.py --extract --methods zero_shot chain_of_thought rag

# Or run a single method
python main.py --extract --methods zero_shot
python main.py --extract --methods chain_of_thought
python main.py --extract --methods rag
```
Output: `results/outputs/{method}/{financial|transcript}/COMPANY_Q_YEAR.json`

**Step 5 — Evaluate results:**
```powershell
python main.py --evaluate
```
Output: `results/evaluation_reports/evaluation_report_TIMESTAMP.{csv,json,html}`

---

## Output File Structure

```
results/
  outputs/
    zero_shot/
      financial/
        BRITANNIA_Q1_2024.json
        BRITANNIA_Q2_2024.json
        ...
      transcript/
        BRITANNIA_Q1_2024.json
        ...
      batch_summary.json
    chain_of_thought/
      financial/  ...
      transcript/ ...
    rag/
      financial/  ...
      transcript/ ...
  evaluation_reports/
    evaluation_report_TIMESTAMP.csv   ← per-document accuracy table
    evaluation_report_TIMESTAMP.json  ← full metrics in JSON
    evaluation_report_TIMESTAMP.html  ← formatted HTML report
```

---

## Evaluation Metrics Explained

### Accuracy Metrics (Financial Documents)

| Metric | Description |
|---|---|
| **Accuracy %** | Percentage of extracted values within 5% of the ground truth |
| **F1 Score** | Harmonic mean of precision and recall for value matching |
| **MAPE** | Mean Absolute Percentage Error vs. ground truth values |

### Accuracy Metrics (Transcript Documents)

| Metric | Description |
|---|---|
| **Similarity** | Cosine similarity between extracted and ground-truth commentary |
| **ROUGE-L** | Longest-common-subsequence overlap with ground truth |
| **BLEU** | N-gram precision vs. ground truth (standard NLP translation metric) |

### Efficiency Metrics (All Methods)

| Metric | Description |
|---|---|
| **Avg Prompt Tokens** | Average input tokens per document |
| **Avg Completion Tokens** | Average output tokens per document |
| **Avg Total Tokens** | Sum of prompt + completion tokens |
| **Avg Cost USD** | Average API cost per document |
| **Avg Latency (s)** | Average wall-clock time per document |
| **Retrieval Time (s)** | *(RAG only)* Time spent on vector store lookup |
| **Retrieval Overhead %** | *(RAG only)* Retrieval time as % of total latency |

---

## Configuration Reference

Key settings in `config.yaml`:

```yaml
rag_methods:
  rag:
    retrieval_k: 5       # Number of chunks retrieved per query
    model: "llama-3.3-70b-versatile"
    temperature: 0.1
    max_tokens: 2000

embeddings:
  model:
    name: "all-MiniLM-L6-v2"
    dimension: 384
```

To change the number of chunks retrieved for RAG, edit `retrieval_k` under `rag_methods.rag`.

---

## Data Naming Convention

All files follow the pattern: `COMPANY_Q{N}_{YEAR}.json`

- `BRITANNIA_Q1_2024.json` → Britannia Industries, Q1 FY2024
- `DABUR_Q3_2025.json` → Dabur India, Q3 FY2025

The evaluator matches predictions to ground truth by filename — so prediction files must use the same naming convention as ground truth files. The extractors derive the filename from `metadata.company`, `metadata.quarter`, and `metadata.year` in the processed document.
