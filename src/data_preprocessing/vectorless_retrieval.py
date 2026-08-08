"""Vectorless RAG retrieval using lexical matching (keywords, term overlap)."""

import json
import re
from pathlib import Path
from typing import Dict, List, Any, Optional
from collections import Counter
import logging

logger = logging.getLogger(__name__)


class VectorlessRetriever:
    """
    Retrieves relevant chunks using keyword/lexical matching instead of embeddings.
    
    Strategies:
    1. Term overlap scoring (TF-like, simpler)
    2. SQLite metadata filtering (document-specific)
    3. No embedding dependency
    """
    
    def __init__(self, chunks_dir: str = "data/processed/chunks", chunk_type: str = "fixed_size"):
        """
        Initialize the vectorless retriever.
        
        Args:
            chunks_dir: Path to directory containing chunk JSON files
            chunk_type: Type of chunks (fixed_size, paragraph, section, etc.)
        """
        self.chunks_dir = Path(chunks_dir)
        self.chunk_type = chunk_type
        self.chunks_cache = {}  # Cache loaded chunks
        
    def _normalize_text(self, text: str) -> str:
        """Normalize text for scoring (lowercase, remove punctuation, etc.)."""
        # Keep alphanumeric and spaces for keyword matching
        text = text.lower()
        text = re.sub(r'[^\w\s]', ' ', text)  # Replace punctuation with space
        text = re.sub(r'\s+', ' ', text).strip()  # Normalize whitespace
        return text
    
    def _extract_keywords(self, text: str, top_k: int = 20) -> set:
        """Extract important keywords from text."""
        normalized = self._normalize_text(text)
        
        # Common stop words to exclude
        stop_words = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
            'of', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have',
            'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should',
            'may', 'might', 'must', 'can', 'as', 'from', 'with', 'by', 'up',
            'about', 'into', 'through', 'during', 'this', 'that', 'these', 'those',
            'it', 'its', 'which', 'what', 'who', 'when', 'where', 'why', 'how'
        }
        
        words = normalized.split()
        # Filter: length > 2, not in stop_words
        filtered = [w for w in words if len(w) > 2 and w not in stop_words]
        
        # Return top unique keywords by frequency
        word_freq = Counter(filtered)
        return set(sorted(word_freq.items(), key=lambda x: x[1], reverse=True)[:top_k])
    
    def _score_chunk(self, query: str, chunk: Dict[str, Any]) -> float:
        """
        Score a chunk based on keyword overlap with query.
        
        Scoring logic:
        - Extract keywords from query
        - Extract keywords from chunk
        - Calculate overlap percentage
        - Boost score if chunk has financial data
        """
        query_keywords = self._extract_keywords(query)
        chunk_keywords = self._extract_keywords(chunk.get('content', ''))
        
        # Extract keyword strings (ignore frequency for now)
        query_words = {kw[0] for kw in query_keywords}
        chunk_words = {kw[0] for kw in chunk_keywords}
        
        # Calculate Jaccard similarity
        if not query_words:
            return 0.0
        
        overlap = len(query_words & chunk_words)
        similarity = overlap / len(query_words | chunk_words) if (query_words | chunk_words) else 0.0
        
        # Boost if chunk contains financial data
        metadata = chunk.get('metadata', {})
        if metadata.get('contains_financial_data', False):
            similarity *= 1.3
        
        # Boost if section_type matches query intent
        if 'financial' in query.lower() and metadata.get('section_type') == 'financial_metrics':
            similarity *= 1.2
        elif 'commentary' in query.lower() and metadata.get('section_type') == 'management_discussion':
            similarity *= 1.2
        
        return min(similarity, 1.0)  # Cap at 1.0
    
    def _load_chunks(self, chunk_file: Path) -> List[Dict[str, Any]]:
        """Load chunks from JSON file with caching."""
        cache_key = str(chunk_file)
        
        if cache_key in self.chunks_cache:
            return self.chunks_cache[cache_key]
        
        if not chunk_file.exists():
            logger.warning(f"Chunk file not found: {chunk_file}")
            return []
        
        try:
            with open(chunk_file, 'r', encoding='utf-8') as f:
                chunks = json.load(f)
            self.chunks_cache[cache_key] = chunks
            logger.info(f"Loaded {len(chunks)} chunks from {chunk_file.name}")
            return chunks
        except Exception as e:
            logger.error(f"Error loading chunks from {chunk_file}: {e}")
            return []
    
    def retrieve_for_document(
        self,
        query: str,
        company: str,
        quarter: str,
        year: int,
        document_type: str,
        k: int = 5,
        chunk_type: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Retrieve chunks for a specific document using keyword matching.
        
        Args:
            query: The retrieval query
            company: Company name (e.g., 'BRITANNIA')
            quarter: Quarter (e.g., 'Q1')
            year: Year (e.g., 2024)
            document_type: 'financial' or 'transcript'
            k: Number of top chunks to return
            chunk_type: Override default chunk_type if specified
        
        Returns:
            List of top-k scored chunks with metadata
        """
        if chunk_type is None:
            chunk_type = self.chunk_type
        
        # Load appropriate chunk file
        chunk_file = self.chunks_dir / f"{document_type}_chunks_{chunk_type}.json"
        all_chunks = self._load_chunks(chunk_file)
        
        if not all_chunks:
            logger.warning(f"No chunks loaded for {document_type}")
            return []
        
        # Filter by document metadata (company, quarter, year, document_type)
        matching_chunks = []
        for chunk in all_chunks:
            metadata = chunk.get('metadata', {})
            
            if (metadata.get('company') == company and
                metadata.get('quarter') == quarter and
                metadata.get('year') == year and
                metadata.get('document_type') == document_type):
                matching_chunks.append(chunk)
        
        # Fallback 1: company + document_type only
        if not matching_chunks:
            logger.warning(
                f"No exact match for {company} {quarter} {year}; "
                f"falling back to company + document_type"
            )
            for chunk in all_chunks:
                metadata = chunk.get('metadata', {})
                if (metadata.get('company') == company and
                    metadata.get('document_type') == document_type):
                    matching_chunks.append(chunk)
        
        # Fallback 2: document_type only
        if not matching_chunks:
            logger.warning(
                f"No company match; falling back to document_type only"
            )
            for chunk in all_chunks:
                metadata = chunk.get('metadata', {})
                if metadata.get('document_type') == document_type:
                    matching_chunks.append(chunk)
        
        if not matching_chunks:
            logger.warning(f"No chunks found after all fallbacks")
            return []
        
        # Score chunks
        scored_chunks = []
        for i, chunk in enumerate(matching_chunks):
            score = self._score_chunk(query, chunk)
            
            chunk_with_score = chunk.copy()
            chunk_with_score['score'] = score
            chunk_with_score['rank'] = i + 1
            scored_chunks.append(chunk_with_score)
        
        # Sort by score descending
        scored_chunks.sort(key=lambda x: x['score'], reverse=True)
        
        # Update ranks
        for i, chunk in enumerate(scored_chunks):
            chunk['rank'] = i + 1
        
        logger.info(
            f"Vectorless retrieval: scored {len(matching_chunks)} chunks, "
            f"returning top {min(k, len(scored_chunks))}"
        )
        
        return scored_chunks[:k]
    
    def retrieve_all_documents(
        self,
        query: str,
        document_type: str,
        k: int = 5,
        chunk_type: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Retrieve chunks from all documents (no document filter).
        Useful for pure semantic matching without document context.
        
        Args:
            query: The retrieval query
            document_type: 'financial' or 'transcript'
            k: Number of top chunks to return
            chunk_type: Override default chunk_type if specified
        
        Returns:
            List of top-k scored chunks
        """
        if chunk_type is None:
            chunk_type = self.chunk_type
        
        # Load chunk file
        chunk_file = self.chunks_dir / f"{document_type}_chunks_{chunk_type}.json"
        all_chunks = self._load_chunks(chunk_file)
        
        if not all_chunks:
            logger.warning(f"No chunks loaded for {document_type}")
            return []
        
        # Score all chunks
        scored_chunks = []
        for i, chunk in enumerate(all_chunks):
            score = self._score_chunk(query, chunk)
            
            chunk_with_score = chunk.copy()
            chunk_with_score['score'] = score
            chunk_with_score['rank'] = i + 1
            scored_chunks.append(chunk_with_score)
        
        # Sort by score
        scored_chunks.sort(key=lambda x: x['score'], reverse=True)
        
        # Update ranks
        for i, chunk in enumerate(scored_chunks):
            chunk['rank'] = i + 1
        
        logger.info(
            f"Vectorless retrieval (all docs): scored {len(all_chunks)} chunks, "
            f"returning top {min(k, len(scored_chunks))}"
        )
        
        return scored_chunks[:k]
