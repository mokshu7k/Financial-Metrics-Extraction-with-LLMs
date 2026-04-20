"""RAG-based extraction pipeline with retrieval."""

import json
import logging
from typing import Dict, List, Any, Optional
from pathlib import Path
from datetime import datetime

from src.prompts.rag_prompt import RAGPrompt
from src.data_preprocessing.vectorless_retrieval import VectorlessRetriever
from src.utils.helpers import timer, retry_on_failure, calculate_cost, safe_json_save

logger = logging.getLogger(__name__)

# Lazy import of FinancialVectorStoreManager to avoid FAISS hangs on Windows
try:
    from src.data_preprocessing.embed_store import FinancialVectorStoreManager
except (ImportError, OSError, KeyError, AttributeError, Exception) as e:
    logger.warning(f"Could not import FinancialVectorStoreManager: {e}")
    logger.warning("Vector-based RAG will not be available, but vectorless RAG will work")
    FinancialVectorStoreManager = None

class RAGExtractor:
    """
    RAG-based extraction that retrieves relevant chunks 
    before generating responses.
    
    Supports both vector-based retrieval (embeddings + FAISS) and 
    vectorless retrieval (lexical/keyword matching).
    """
    
    def __init__(
        self,
        model_name: str = "gpt-4",
        temperature: float = 0.1,
        max_tokens: int = 2000,
        retrieval_k: int = 5,
        vector_store_manager: Optional[FinancialVectorStoreManager] = None,
        api_client=None,
        vectorless: bool = False,
        chunks_dir: str = "data/processed/chunks",
        chunk_type: str = "fixed_size"
    ):
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.retrieval_k = retrieval_k
        self.vector_store_manager = vector_store_manager
        self.api_client = api_client
        self.vectorless = vectorless
        
        # Initialize vectorless retriever if enabled
        if self.vectorless:
            self.vectorless_retriever = VectorlessRetriever(
                chunks_dir=chunks_dir,
                chunk_type=chunk_type
            )
            logger.info("RAGExtractor initialized with VECTORLESS retrieval")
        else:
            self.vectorless_retriever = None
            logger.info("RAGExtractor initialized with VECTOR-BASED retrieval")
        
        self.prompt_generator = RAGPrompt()
        
        # Track metrics
        self.total_cost = 0.0
        self.total_tokens = 0
        self.num_requests = 0
        self.num_retrievals = 0
        self.total_retrieval_time = 0.0
    
    @retry_on_failure(max_attempts=3, delay_seconds=2.0)
    def _call_llm(self, prompt: str) -> Dict[str, Any]:
        """Make API call to LLM."""
        start_time = datetime.now()
        
        try:
            if self.api_client and hasattr(self.api_client, 'chat'):
                response = self.api_client.chat.completions.create(
                    model=self.model_name,
                    messages=[
                        {
                            "role": "system", 
                            "content": "You are a financial analyst using provided context to extract accurate information."
                        },
                        {"role": "user", "content": prompt}
                    ],
                    temperature=self.temperature,
                    max_tokens=self.max_tokens
                )
                
                content = response.choices[0].message.content
                prompt_tokens = response.usage.prompt_tokens
                completion_tokens = response.usage.completion_tokens
                
            else:
                raise ValueError(f"Unsupported client or client not initialized for model: {self.model_name}")
            
            cost = calculate_cost(prompt_tokens, completion_tokens, self.model_name)
            latency = (datetime.now() - start_time).total_seconds()
            
            self.total_cost += cost
            self.total_tokens += prompt_tokens + completion_tokens
            self.num_requests += 1
            
            logger.info(f"RAG API call completed in {latency:.2f}s, cost: ${cost:.4f}")
            
            return {
                "content": content,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "cost": cost,
                "latency_seconds": latency
            }
            
        except Exception as e:
            logger.error(f"RAG LLM API call failed: {e}")
            raise
    
    def _retrieve_contexts(
        self,
        query: str,
        company: str,
        quarter: str,
        year: int,
        document_type: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Retrieve relevant document chunks using either vectorless or vector-based method.

        If vectorless mode is enabled, uses keyword/lexical matching.
        Otherwise, uses embeddings-based semantic search with fallback strategies.

        Problem context
        ----------------
        All quarterly financial reports contain nearly-identical language (revenue,
        profit, EPS, margins …).  A global semantic search therefore cannot reliably
        distinguish BRITANNIA Q1 2024 from BRITANNIA Q3 2025 — the embeddings are
        too similar.

        Solutions
        ---------
        VECTORLESS (keyword-based):
          - Strategy 0: Document-specific keyword/term overlap matching.
          - No embeddings needed, fast and lightweight.

        VECTOR-BASED (embedding-based):
          - Strategy 1: Document-specific retrieval via SQLite + FAISS.
          - Strategy 2: Broad semantic search with metadata post-filter.
          - Strategy 3: Pure semantic search with no filter (last resort).
        """
        start_time = datetime.now()
        retrieved = []

        # ═══════════════════════════════════════════════════════════════════════════════
        # VECTORLESS PATH: Use keyword matching instead of embeddings
        # ═══════════════════════════════════════════════════════════════════════════════
        if self.vectorless:
            if not self.vectorless_retriever:
                logger.error("Vectorless mode enabled but retriever not initialized")
                return []

            try:
                logger.info(
                    f"RAG Retrieval – VECTORLESS (keyword-based): "
                    f"{company} {quarter} {year} {document_type}"
                )
                retrieved = self.vectorless_retriever.retrieve_for_document(
                    query=query,
                    company=company,
                    quarter=str(quarter),
                    year=int(year),
                    document_type=document_type or 'financial',
                    k=self.retrieval_k
                )
                logger.info(
                    f"RAG Retrieval – VECTORLESS: retrieved {len(retrieved)} chunks"
                )
            except Exception as e:
                logger.error(f"RAG Retrieval – VECTORLESS failed: {e}")

            retrieval_time = (datetime.now() - start_time).total_seconds()
            self.total_retrieval_time += retrieval_time
            self.num_retrievals += 1

            if retrieved:
                logger.info(
                    f"✓ Retrieved {len(retrieved)} contexts in {retrieval_time:.2f}s (vectorless)"
                )
                logger.info(
                    f"  Top scores: {[c.get('score', 0) for c in retrieved[:3]]}"
                )
            else:
                logger.warning(
                    f"✗ NO contexts retrieved (vectorless) for {company} {quarter} {year}: {query[:80]}…"
                )

            return retrieved

        # ═══════════════════════════════════════════════════════════════════════════════
        # VECTOR-BASED PATH: Use embeddings + semantic search
        # ═══════════════════════════════════════════════════════════════════════════════
        if not self.vector_store_manager:
            logger.error("No vector store manager initialized")
            return []

        # ── Strategy 1: document-specific retrieval (avoids cross-document confusion) ─
        try:
            logger.info(
                f"RAG Retrieval – Strategy 1 (document-specific): "
                f"{company} {quarter} {year} {document_type}"
            )
            retrieved = self.vector_store_manager.search_chunks_for_document(
                query=query,
                company=company,
                quarter=str(quarter),
                year=int(year),
                document_type=document_type or '',
                k=self.retrieval_k
            )
            logger.info(
                f"RAG Retrieval – Strategy 1: retrieved {len(retrieved)} chunks"
            )
        except Exception as e:
            logger.warning(f"RAG Retrieval – Strategy 1 failed: {e}")

        # ── Strategy 2: semantic search + metadata post-filter ────────────────────────
        if not retrieved:
            try:
                filter_criteria: Dict[str, Any] = {'company': company}
                if document_type:
                    filter_criteria['document_type'] = document_type

                logger.info(
                    f"RAG Retrieval – Strategy 2 (semantic + filter): {filter_criteria}"
                )
                retrieved = self.vector_store_manager.search_similar_chunks(
                    query=query,
                    k=self.retrieval_k,
                    filter_criteria=filter_criteria
                )
                logger.info(
                    f"RAG Retrieval – Strategy 2: retrieved {len(retrieved)} chunks"
                )
            except Exception as e:
                logger.warning(f"RAG Retrieval – Strategy 2 failed: {e}")

        # ── Strategy 3: pure semantic search – no filter ──────────────────────────────
        if not retrieved:
            try:
                logger.info("RAG Retrieval – Strategy 3 (pure semantic, no filter)")
                retrieved = self.vector_store_manager.search_similar_chunks(
                    query=query,
                    k=self.retrieval_k,
                    filter_criteria=None
                )
                logger.info(
                    f"RAG Retrieval – Strategy 3: retrieved {len(retrieved)} chunks"
                )
            except Exception as e:
                logger.error(f"RAG Retrieval – all strategies failed: {e}")

        retrieval_time = (datetime.now() - start_time).total_seconds()
        self.total_retrieval_time += retrieval_time
        self.num_retrievals += 1

        if retrieved:
            logger.info(
                f"✓ Retrieved {len(retrieved)} contexts in {retrieval_time:.2f}s"
            )
            logger.info(
                f"  Top scores: {[c.get('score', 0) for c in retrieved[:3]]}"
            )
        else:
            logger.warning(
                f"✗ NO contexts retrieved for {company} {quarter} {year}: {query[:80]}…"
            )

        return retrieved
    
    def extract_metrics(
        self,
        company: str,
        quarter: str,
        year: int,
        query: str = "Extract all financial metrics including revenue, profit, EPS, assets, liabilities, margins"
    ) -> Dict[str, Any]:
        """Extract metrics using RAG."""
        logger.info(f"Extracting metrics for {company} {quarter} {year} (RAG)")
        
        # Retrieve relevant contexts
        contexts = self._retrieve_contexts(
            query=query,
            company=company,
            quarter=quarter,
            year=year,
            document_type='financial'
        )
        
        if not contexts:
            logger.warning("⚠ No contexts retrieved, using fallback message")
            contexts = [{
                "content": f"No specific context found for {company} {quarter} {year}. Extract what you can from general knowledge.",
                "score": 0.0,
                "chunk_id": "fallback",
                "section_type": "none"
            }]
        
        # Log retrieved content for debugging
        logger.info(f"RAG Context Preview:")
        for i, ctx in enumerate(contexts[:2]):
            logger.info(f"  Context {i+1}: {ctx.get('content', '')[:200]}...")
        
        # Generate prompt with contexts
        prompt = self.prompt_generator.create_extraction_prompt(
            company=company,
            quarter=quarter,
            year=year,
            query=query,
            retrieved_contexts=contexts
        )
        
        # Call LLM
        response = self._call_llm(prompt)
        
        # Parse response
        content = response["content"]
        
        try:
            json_start = content.find('{')
            json_end = content.rfind('}') + 1
            
            if json_start != -1 and json_end > json_start:
                json_str = content[json_start:json_end]
                extracted_data = json.loads(json_str)
            else:
                extracted_data = {
                    "error": "No JSON found in response",
                    "raw_response": content[:500]
                }
                
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse RAG JSON response: {e}")
            extracted_data = {
                "error": "Invalid JSON response",
                "raw_response": content[:500]
            }
        
        result = {
            "method": "rag",
            "model": self.model_name,
            "timestamp": datetime.now().isoformat(),
            "retrieval": {
                "num_contexts": len(contexts),
                "top_scores": [c.get('score', 0) for c in contexts[:3]],
                "retrieval_time_seconds": self.total_retrieval_time / self.num_retrievals if self.num_retrievals > 0 else 0,
                "contexts_used": [
                    {
                        "chunk_id": c.get('chunk_id', 'unknown'),
                        "score": c.get('score', 0),
                        "section_type": c.get('section_type', 'unknown')
                    }
                    for c in contexts
                ]
            },
            "extraction": extracted_data,
            "usage": {
                "prompt_tokens": response["prompt_tokens"],
                "completion_tokens": response["completion_tokens"],
                "total_tokens": response["prompt_tokens"] + response["completion_tokens"],
                "cost_usd": response["cost"],
                "latency_seconds": response["latency_seconds"]
            }
        }
        
        return result
    
    def extract_commentary(
        self,
        company: str,
        quarter: str,
        year: int,
        query: str = "Extract management commentary on revenue, profitability, outlook, challenges, initiatives, and market conditions"
    ) -> Dict[str, Any]:
        """Extract commentary using RAG."""
        logger.info(f"Extracting commentary for {company} {quarter} {year} (RAG)")
        
        # Retrieve relevant contexts from transcripts
        contexts = self._retrieve_contexts(
            query=query,
            company=company,
            quarter=quarter,
            year=year,
            document_type='transcript'
        )
        
        if not contexts:
            logger.warning("⚠ No transcript contexts retrieved, using fallback")
            contexts = [{
                "content": f"No specific transcript context found for {company} {quarter} {year}. Extract what you can from general knowledge.",
                "score": 0.0,
                "chunk_id": "fallback",
                "section_type": "none"
            }]
        
        # Log retrieved content for debugging
        logger.info(f"RAG Context Preview:")
        for i, ctx in enumerate(contexts[:2]):
            logger.info(f"  Context {i+1}: {ctx.get('content', '')[:200]}...")
        
        # Generate prompt
        prompt = self.prompt_generator.create_commentary_extraction_prompt(
            company=company,
            quarter=quarter,
            year=year,
            query=query,
            retrieved_contexts=contexts
        )
        
        # Call LLM
        response = self._call_llm(prompt)
        
        # Parse response
        content = response["content"]
        
        try:
            json_start = content.find('{')
            json_end = content.rfind('}') + 1
            
            if json_start != -1 and json_end > json_start:
                json_str = content[json_start:json_end]
                extracted_data = json.loads(json_str)
            else:
                extracted_data = {
                    "error": "No JSON found in response",
                    "raw_response": content[:500]
                }
                
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse RAG JSON response: {e}")
            extracted_data = {
                "error": "Invalid JSON response",
                "raw_response": content[:500]
            }
        
        result = {
            "method": "rag",
            "model": self.model_name,
            "timestamp": datetime.now().isoformat(),
            "retrieval": {
                "num_contexts": len(contexts),
                "top_scores": [c.get('score', 0) for c in contexts[:3]],
                "retrieval_time_seconds": self.total_retrieval_time / self.num_retrievals if self.num_retrievals > 0 else 0,
                "contexts_used": [
                    {
                        "chunk_id": c.get('chunk_id', 'unknown'),
                        "score": c.get('score', 0),
                        "section_type": c.get('section_type', 'unknown')
                    }
                    for c in contexts
                ]
            },
            "extraction": extracted_data,
            "usage": {
                "prompt_tokens": response["prompt_tokens"],
                "completion_tokens": response["completion_tokens"],
                "total_tokens": response["prompt_tokens"] + response["completion_tokens"],
                "cost_usd": response["cost"],
                "latency_seconds": response["latency_seconds"]
            }
        }
        
        return result
    
    def batch_extract(
        self,
        documents: List[Dict[str, Any]],
        output_dir: str = "results/outputs/rag"
    ) -> List[Dict[str, Any]]:
        """Batch extraction with RAG."""
        results = []
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Create subdirectories for financial and transcript
        financial_dir = output_path / "financial"
        transcript_dir = output_path / "transcript"
        financial_dir.mkdir(parents=True, exist_ok=True)
        transcript_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Starting RAG batch extraction for {len(documents)} documents")
        
        for i, doc in enumerate(documents):
            # Extract metadata - handle both nested and flat structures
            metadata = doc.get('metadata', {})
            company = metadata.get('company', doc.get('company', 'Unknown'))
            quarter = metadata.get('quarter', doc.get('quarter', 'Unknown'))
            year = metadata.get('year', doc.get('year', 0))
            doc_type = metadata.get('document_type', doc.get('document_type', 'unknown'))
            
            logger.info(f"Processing document {i+1}/{len(documents)} (RAG): {company} ({doc_type})")
            
            try:
                if doc_type == 'financial':
                    result = self.extract_metrics(
                        company=company,
                        quarter=quarter,
                        year=year
                    )
                    filename = f"{company}_{quarter}_{year}.json"
                    safe_json_save(result, financial_dir / filename)
                else:
                    result = self.extract_commentary(
                        company=company,
                        quarter=quarter,
                        year=year
                    )
                    filename = f"{company}_{quarter}_{year}.json"
                    safe_json_save(result, transcript_dir / filename)
                
                results.append(result)
                
            except Exception as e:
                logger.error(f"Failed to process document {i+1}: {e}")
                results.append({
                    "error": str(e),
                    "document": company
                })
        
        summary = {
            "method": "rag",
            "model": self.model_name,
            "retrieval_k": self.retrieval_k,
            "total_documents": len(documents),
            "financial_documents": len([r for r in results if r.get('extraction', {}).get('metrics')]),
            "transcript_documents": len([r for r in results if r.get('extraction', {}).get('commentary')]),
            "successful_extractions": len([r for r in results if "error" not in r.get("extraction", {})]),
            "failed_extractions": len([r for r in results if "error" in r.get("extraction", {})]),
            "total_retrievals": self.num_retrievals,
            "avg_retrieval_time_seconds": self.total_retrieval_time / self.num_retrievals if self.num_retrievals > 0 else 0,
            "total_cost_usd": self.total_cost,
            "total_tokens": self.total_tokens,
            "avg_cost_per_doc": self.total_cost / len(documents) if documents else 0,
            "timestamp": datetime.now().isoformat()
        }
        
        safe_json_save(summary, output_path / "batch_summary.json")
        
        logger.info(f"RAG batch extraction complete. Total cost: ${self.total_cost:.4f}")
        
        return results
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get extraction statistics."""
        return {
            "method": "rag",
            "model": self.model_name,
            "retrieval_k": self.retrieval_k,
            "total_requests": self.num_requests,
            "total_retrievals": self.num_retrievals,
            "total_tokens": self.total_tokens,
            "total_cost_usd": self.total_cost,
            "avg_cost_per_request": self.total_cost / self.num_requests if self.num_requests > 0 else 0,
            "avg_tokens_per_request": self.total_tokens / self.num_requests if self.num_requests > 0 else 0,
            "avg_retrieval_time_seconds": self.total_retrieval_time / self.num_retrievals if self.num_retrievals > 0 else 0
        }