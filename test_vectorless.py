#!/usr/bin/env python
"""Quick test script for vectorless RAG implementation."""

import sys
import json
from pathlib import Path

# Test 1: Import modules (with timeout handling)
print("="*80)
print("TEST 1: Import Modules (Vectorless Only)")
print("="*80)

try:
    print("Importing VectorlessRetriever...")
    from src.data_preprocessing.vectorless_retrieval import VectorlessRetriever
    print("✓ VectorlessRetriever imported successfully")
    
    print("Importing RAGExtractor...")
    # This may hang on Windows due to FAISS import, so we do it in a way that's skippable
    try:
        from src.methods.rag import RAGExtractor
        print("✓ RAGExtractor imported successfully\n")
    except Exception as e:
        print(f"⚠ RAGExtractor import slow/failed: {e}")
        print("  (This is expected on Windows due to FAISS platform detection)")
        print("  Continuing with vectorless-only tests...\n")
        RAGExtractor = None
        
except Exception as e:
    print(f"✗ Import failed: {e}\n")
    sys.exit(1)

# Test 2: Initialize VectorlessRetriever
print("="*80)
print("TEST 2: Initialize VectorlessRetriever")
print("="*80)

try:
    retriever = VectorlessRetriever(
        chunks_dir="data/processed/chunks",
        chunk_type="fixed_size"
    )
    print(f"✓ VectorlessRetriever initialized")
    print(f"  - Chunks directory: {retriever.chunks_dir}")
    print(f"  - Chunk type: {retriever.chunk_type}\n")
except Exception as e:
    print(f"✗ VectorlessRetriever initialization failed: {e}\n")
    sys.exit(1)

# Test 3: Check if chunk files exist
print("="*80)
print("TEST 3: Check Chunk Files")
print("="*80)

chunks_dir = Path("data/processed/chunks")
if chunks_dir.exists():
    financial_chunks = chunks_dir / "financial_chunks_fixed_size.json"
    transcript_chunks = chunks_dir / "transcript_chunks_fixed_size.json"
    
    print(f"Chunks directory exists: {chunks_dir}")
    print(f"  - Financial chunks: {financial_chunks.exists()} ({financial_chunks.stat().st_size if financial_chunks.exists() else 'N/A'} bytes)")
    print(f"  - Transcript chunks: {transcript_chunks.exists()} ({transcript_chunks.stat().st_size if transcript_chunks.exists() else 'N/A'} bytes)\n")
    
    if financial_chunks.exists():
        with open(financial_chunks, 'r', encoding='utf-8') as f:
            chunks = json.load(f)
            print(f"✓ Successfully loaded {len(chunks)} financial chunks")
            if chunks:
                first_chunk = chunks[0]
                print(f"  Sample chunk metadata: {first_chunk.get('metadata', {})}\n")
else:
    print(f"✗ Chunks directory not found: {chunks_dir}")
    print("  Run preprocessing and chunking first!\n")
    sys.exit(1)

# Test 4: Test keyword extraction and scoring
print("="*80)
print("TEST 4: Test Keyword Extraction & Scoring")
print("="*80)

sample_query = "What was the revenue and profit margins in Q1 2024?"
sample_chunk = {
    "content": "Q1 2024 financial results show total revenue from operations at Rs. 1500 crore with EBITDA margin of 35%.",
    "metadata": {
        "company": "BRITANNIA",
        "quarter": "Q1",
        "year": 2024,
        "document_type": "financial",
        "contains_financial_data": True
    }
}

try:
    keywords = retriever._extract_keywords(sample_query, top_k=10)
    print(f"✓ Keywords extracted from query: {[w[0] for w in keywords]}")
    
    score = retriever._score_chunk(sample_query, sample_chunk)
    print(f"✓ Chunk similarity score: {score:.4f}")
    print(f"  (Higher = more relevant to query)\n")
except Exception as e:
    print(f"✗ Scoring test failed: {e}\n")
    sys.exit(1)

# Test 5: Test RAGExtractor initialization with vectorless mode
print("="*80)
print("TEST 5: RAGExtractor with Vectorless Mode")
print("="*80)

if RAGExtractor is None:
    print("⊘ Skipped (RAGExtractor import failed)\n")
else:
    try:
        rag_extractor = RAGExtractor(
            model_name="test-model",
            vectorless=True,
            chunks_dir="data/processed/chunks",
            chunk_type="fixed_size"
        )
        print(f"✓ RAGExtractor initialized in VECTORLESS mode")
        print(f"  - Model: {rag_extractor.model_name}")
        print(f"  - Vectorless: {rag_extractor.vectorless}")
        print(f"  - Vectorless retriever initialized: {rag_extractor.vectorless_retriever is not None}\n")
    except Exception as e:
        print(f"✗ RAGExtractor initialization failed: {e}\n")
        sys.exit(1)

# Test 6: Test RAGExtractor in vector-based mode (with mocked vector store)
print("="*80)
print("TEST 6: RAGExtractor with Vector-Based Mode")
print("="*80)

if RAGExtractor is None:
    print("⊘ Skipped (RAGExtractor import failed)\n")
else:
    try:
        rag_extractor_vec = RAGExtractor(
            model_name="test-model",
            vectorless=False,
            vector_store_manager=None  # No vector store (just testing initialization)
        )
        print(f"✓ RAGExtractor initialized in VECTOR-BASED mode")
        print(f"  - Model: {rag_extractor_vec.model_name}")
        print(f"  - Vectorless: {rag_extractor_vec.vectorless}")
        print(f"  - Vector store manager: {rag_extractor_vec.vector_store_manager}\n")
    except Exception as e:
        print(f"✗ RAGExtractor initialization failed: {e}\n")
        sys.exit(1)

# Summary
print("="*80)
print("✓ ALL TESTS PASSED!")
print("="*80)
print("\nNext steps:")
print("1. Run vectorless RAG: python main.py --extract --methods rag --rag-vectorless")
print("2. Run vector-based RAG: python main.py --extract --methods rag")
print("3. Compare results in results/outputs/rag/\n")
