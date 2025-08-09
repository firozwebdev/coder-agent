"""Hybrid retrieval system combining keyword and vector search."""

import asyncio
import time
from typing import List, Dict, Any, Optional, Set
from collections import defaultdict

from .base import BaseRetriever, Document, RetrievalResult
from .keyword_search import WhooshRetriever, BM25Retriever
from .vector_search import ChromaRetriever, CrossEncoderReranker
from ..config import get_config
from ..utils.logging import get_logger
from ..utils.text_processing import calculate_complexity_score

logger = get_logger(__name__)


class HybridRetriever(BaseRetriever):
    """3-stage hybrid retrieval: Keyword → Vector → Reranking."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        if config is None:
            config = get_config().retrieval
        else:
            config = type('Config', (), config)()
        
        self.config = config
        
        # Initialize retrievers
        self.keyword_retriever = BM25Retriever()  # Fast keyword search
        self.vector_retriever = ChromaRetriever(
            embedding_model=config.embedding_model,
            persist_directory=get_config().database.vector_db_path
        )
        
        # Initialize reranker
        self.reranker = CrossEncoderReranker(config.reranker_model)
        
        # Cache for performance
        self._query_cache: Dict[str, RetrievalResult] = {}
        self._cache_ttl = 3600  # 1 hour
        self._cache_timestamps: Dict[str, float] = {}
    
    def _is_cache_valid(self, query: str) -> bool:
        """Check if cached result is still valid."""
        if query not in self._query_cache:
            return False
        
        timestamp = self._cache_timestamps.get(query, 0)
        return (time.time() - timestamp) < self._cache_ttl
    
    def _cache_result(self, query: str, result: RetrievalResult) -> None:
        """Cache a retrieval result."""
        self._query_cache[query] = result
        self._cache_timestamps[query] = time.time()
        
        # Simple cache cleanup (remove oldest if too many entries)
        if len(self._query_cache) > 100:
            oldest_query = min(self._cache_timestamps.keys(), 
                             key=lambda k: self._cache_timestamps[k])
            del self._query_cache[oldest_query]
            del self._cache_timestamps[oldest_query]
    
    async def index_document(self, document: Document) -> bool:
        """Index a single document in both retrievers."""
        keyword_success = await self.keyword_retriever.index_document(document)
        vector_success = await self.vector_retriever.index_document(document)
        
        return keyword_success and vector_success
    
    async def index_documents(self, documents: List[Document]) -> int:
        """Index multiple documents in both retrievers."""
        # Index in parallel
        keyword_task = self.keyword_retriever.index_documents(documents)
        vector_task = self.vector_retriever.index_documents(documents)
        
        keyword_count, vector_count = await asyncio.gather(keyword_task, vector_task)
        
        # Return minimum count (both must succeed)
        return min(keyword_count, vector_count)
    
    async def search(self, query: str, limit: int = 10, **kwargs) -> RetrievalResult:
        """
        Perform 3-stage hybrid search.
        
        Stage 1: Keyword search (fast pre-filter)
        Stage 2: Vector search (semantic understanding)
        Stage 3: Cross-encoder reranking (precision boost)
        """
        # Check cache first
        if self._is_cache_valid(query):
            logger.debug(f"Returning cached result for query: {query[:50]}...")
            return self._query_cache[query]
        
        start_time = time.time()
        
        try:
            # Calculate query complexity to adjust search strategy
            complexity = calculate_complexity_score(query)
            
            # Stage 1: Keyword search for fast pre-filtering
            keyword_limit = min(self.config.top_k * 2, 30)  # Get more candidates
            keyword_result = await self.keyword_retriever.search(
                query, limit=keyword_limit
            )
            
            # Stage 2: Vector search for semantic understanding
            vector_limit = self.config.top_k
            vector_result = await self.vector_retriever.search(
                query, limit=vector_limit
            )
            
            # Combine and deduplicate results
            combined_docs = self._combine_results(
                keyword_result.documents, 
                vector_result.documents,
                complexity
            )
            
            # Stage 3: Reranking for final precision
            if len(combined_docs) > self.config.rerank_top:
                final_docs = await self.reranker.rerank(
                    query, combined_docs, top_k=self.config.rerank_top
                )
            else:
                final_docs = combined_docs
            
            # Limit to requested number
            final_docs = final_docs[:limit]
            
            retrieval_time = time.time() - start_time
            
            result = RetrievalResult(
                documents=final_docs,
                query=query,
                total_found=len(final_docs),
                retrieval_time=retrieval_time,
                metadata={
                    'retriever': 'hybrid',
                    'keyword_found': len(keyword_result.documents),
                    'vector_found': len(vector_result.documents),
                    'combined_found': len(combined_docs),
                    'complexity_score': complexity,
                    'stages': ['keyword', 'vector', 'rerank']
                }
            )
            
            # Cache the result
            self._cache_result(query, result)
            
            return result
            
        except Exception as e:
            logger.error(f"Hybrid search failed: {e}")
            return RetrievalResult(
                documents=[],
                query=query,
                total_found=0,
                retrieval_time=time.time() - start_time,
                metadata={'error': str(e)}
            )
    
    def _combine_results(self, keyword_docs: List[Document], 
                        vector_docs: List[Document], 
                        complexity: float) -> List[Document]:
        """
        Combine and score documents from different retrievers.
        
        Args:
            keyword_docs: Documents from keyword search
            vector_docs: Documents from vector search
            complexity: Query complexity score
        
        Returns:
            Combined and scored documents
        """
        # Create a map to track documents and their scores
        doc_scores: Dict[str, Dict[str, Any]] = defaultdict(lambda: {
            'document': None,
            'keyword_score': 0.0,
            'vector_score': 0.0,
            'combined_score': 0.0
        })
        
        # Add keyword search results
        for doc in keyword_docs:
            doc_scores[doc.id]['document'] = doc
            doc_scores[doc.id]['keyword_score'] = doc.score or 0.0
        
        # Add vector search results
        for doc in vector_docs:
            if doc_scores[doc.id]['document'] is None:
                doc_scores[doc.id]['document'] = doc
            doc_scores[doc.id]['vector_score'] = doc.score or 0.0
        
        # Calculate combined scores based on complexity
        # Higher complexity queries benefit more from vector search
        keyword_weight = 0.7 - (complexity * 0.4)  # 0.3 to 0.7
        vector_weight = 0.3 + (complexity * 0.4)   # 0.3 to 0.7
        
        combined_docs = []
        for doc_id, scores in doc_scores.items():
            if scores['document'] is not None:
                # Normalize scores to 0-1 range
                norm_keyword = min(scores['keyword_score'] / 10.0, 1.0)
                norm_vector = scores['vector_score']  # Already 0-1
                
                # Calculate combined score
                combined_score = (
                    keyword_weight * norm_keyword + 
                    vector_weight * norm_vector
                )
                
                doc = scores['document']
                doc.score = combined_score
                doc.metadata.update({
                    'keyword_score': scores['keyword_score'],
                    'vector_score': scores['vector_score'],
                    'combined_score': combined_score,
                    'keyword_weight': keyword_weight,
                    'vector_weight': vector_weight
                })
                
                combined_docs.append(doc)
        
        # Sort by combined score
        combined_docs.sort(key=lambda x: x.score or 0, reverse=True)
        
        return combined_docs
    
    async def delete_document(self, doc_id: str) -> bool:
        """Delete a document from both retrievers."""
        keyword_success = await self.keyword_retriever.delete_document(doc_id)
        vector_success = await self.vector_retriever.delete_document(doc_id)
        
        # Clear cache since index changed
        self._query_cache.clear()
        self._cache_timestamps.clear()
        
        return keyword_success and vector_success
    
    async def clear_index(self) -> bool:
        """Clear all documents from both retrievers."""
        keyword_success = await self.keyword_retriever.clear_index()
        vector_success = await self.vector_retriever.clear_index()
        
        # Clear cache
        self._query_cache.clear()
        self._cache_timestamps.clear()
        
        return keyword_success and vector_success
    
    async def get_stats(self) -> Dict[str, Any]:
        """Get combined statistics from both retrievers."""
        keyword_stats = await self.keyword_retriever.get_stats()
        vector_stats = await self.vector_retriever.get_stats()
        
        return {
            'type': 'hybrid',
            'keyword_retriever': keyword_stats,
            'vector_retriever': vector_stats,
            'cache_size': len(self._query_cache),
            'reranker_model': self.reranker.model_name
        }
