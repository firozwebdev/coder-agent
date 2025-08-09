"""Semantic caching system for common code patterns and solutions."""

import time
import hashlib
import pickle
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass
import numpy as np
from sentence_transformers import SentenceTransformer

from ..utils.logging import get_logger
from ..config import get_config

logger = get_logger(__name__)


@dataclass
class CacheEntry:
    """Cached response entry."""
    query: str
    response: str
    embedding: List[float]
    timestamp: float
    access_count: int
    metadata: Dict[str, Any]


class SemanticCache:
    """Semantic cache using vector similarity for code patterns."""
    
    def __init__(self, similarity_threshold: float = 0.85, max_entries: int = 1000):
        self.similarity_threshold = similarity_threshold
        self.max_entries = max_entries
        self.cache: Dict[str, CacheEntry] = {}
        
        # Initialize embedding model for semantic similarity
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
        
        # Performance metrics
        self.hits = 0
        self.misses = 0
        self.total_queries = 0
        
        logger.info(f"Semantic cache initialized with threshold {similarity_threshold}")
    
    def _generate_key(self, query: str) -> str:
        """Generate cache key from query."""
        return hashlib.md5(query.encode()).hexdigest()
    
    def _calculate_similarity(self, embedding1: List[float], embedding2: List[float]) -> float:
        """Calculate cosine similarity between embeddings."""
        try:
            vec1 = np.array(embedding1)
            vec2 = np.array(embedding2)
            
            dot_product = np.dot(vec1, vec2)
            norm1 = np.linalg.norm(vec1)
            norm2 = np.linalg.norm(vec2)
            
            if norm1 == 0 or norm2 == 0:
                return 0.0
            
            return dot_product / (norm1 * norm2)
        except Exception as e:
            logger.error(f"Error calculating similarity: {e}")
            return 0.0
    
    def _find_similar_entry(self, query_embedding: List[float]) -> Optional[CacheEntry]:
        """Find most similar cached entry."""
        best_similarity = 0.0
        best_entry = None
        
        for entry in self.cache.values():
            similarity = self._calculate_similarity(query_embedding, entry.embedding)
            
            if similarity > best_similarity and similarity >= self.similarity_threshold:
                best_similarity = similarity
                best_entry = entry
        
        return best_entry
    
    def get(self, query: str) -> Optional[str]:
        """Get cached response for query."""
        self.total_queries += 1
        
        try:
            # Generate embedding for query
            query_embedding = self.embedder.encode(query).tolist()
            
            # First try exact match
            key = self._generate_key(query)
            if key in self.cache:
                entry = self.cache[key]
                entry.access_count += 1
                self.hits += 1
                logger.debug(f"Cache hit (exact): {query[:50]}...")
                return entry.response
            
            # Try semantic similarity match
            similar_entry = self._find_similar_entry(query_embedding)
            if similar_entry:
                similar_entry.access_count += 1
                self.hits += 1
                logger.debug(f"Cache hit (semantic): {query[:50]}...")
                return similar_entry.response
            
            # Cache miss
            self.misses += 1
            logger.debug(f"Cache miss: {query[:50]}...")
            return None
            
        except Exception as e:
            logger.error(f"Error getting from cache: {e}")
            self.misses += 1
            return None
    
    def put(self, query: str, response: str, metadata: Optional[Dict[str, Any]] = None) -> None:
        """Cache a query-response pair."""
        try:
            # Generate embedding
            query_embedding = self.embedder.encode(query).tolist()
            
            # Create cache entry
            entry = CacheEntry(
                query=query,
                response=response,
                embedding=query_embedding,
                timestamp=time.time(),
                access_count=1,
                metadata=metadata or {}
            )
            
            # Store with key
            key = self._generate_key(query)
            self.cache[key] = entry
            
            # Cleanup if cache is too large
            if len(self.cache) > self.max_entries:
                self._cleanup_cache()
            
            logger.debug(f"Cached response for: {query[:50]}...")
            
        except Exception as e:
            logger.error(f"Error caching response: {e}")
    
    def _cleanup_cache(self) -> None:
        """Remove least recently used entries."""
        try:
            # Sort by access count and timestamp
            sorted_entries = sorted(
                self.cache.items(),
                key=lambda x: (x[1].access_count, x[1].timestamp)
            )
            
            # Remove oldest 20% of entries
            remove_count = len(sorted_entries) // 5
            for i in range(remove_count):
                key, _ = sorted_entries[i]
                del self.cache[key]
            
            logger.info(f"Cache cleanup: removed {remove_count} entries")
            
        except Exception as e:
            logger.error(f"Error during cache cleanup: {e}")
    
    def invalidate_pattern(self, pattern: str) -> int:
        """Invalidate cache entries matching a pattern."""
        removed_count = 0
        keys_to_remove = []
        
        for key, entry in self.cache.items():
            if pattern.lower() in entry.query.lower():
                keys_to_remove.append(key)
        
        for key in keys_to_remove:
            del self.cache[key]
            removed_count += 1
        
        logger.info(f"Invalidated {removed_count} cache entries matching pattern: {pattern}")
        return removed_count
    
    def clear(self) -> None:
        """Clear all cache entries."""
        self.cache.clear()
        self.hits = 0
        self.misses = 0
        self.total_queries = 0
        logger.info("Cache cleared")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        hit_rate = (self.hits / max(self.total_queries, 1)) * 100
        
        return {
            "total_entries": len(self.cache),
            "total_queries": self.total_queries,
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate_percent": round(hit_rate, 2),
            "similarity_threshold": self.similarity_threshold,
            "max_entries": self.max_entries
        }
    
    def get_top_queries(self, limit: int = 10) -> List[Tuple[str, int]]:
        """Get most frequently accessed queries."""
        sorted_entries = sorted(
            self.cache.values(),
            key=lambda x: x.access_count,
            reverse=True
        )
        
        return [(entry.query[:100], entry.access_count) for entry in sorted_entries[:limit]]
    
    def save_to_disk(self, filepath: str) -> bool:
        """Save cache to disk."""
        try:
            with open(filepath, 'wb') as f:
                pickle.dump({
                    'cache': self.cache,
                    'hits': self.hits,
                    'misses': self.misses,
                    'total_queries': self.total_queries
                }, f)
            
            logger.info(f"Cache saved to {filepath}")
            return True
            
        except Exception as e:
            logger.error(f"Error saving cache: {e}")
            return False
    
    def load_from_disk(self, filepath: str) -> bool:
        """Load cache from disk."""
        try:
            with open(filepath, 'rb') as f:
                data = pickle.load(f)
            
            self.cache = data['cache']
            self.hits = data['hits']
            self.misses = data['misses']
            self.total_queries = data['total_queries']
            
            logger.info(f"Cache loaded from {filepath} ({len(self.cache)} entries)")
            return True
            
        except Exception as e:
            logger.error(f"Error loading cache: {e}")
            return False


# Global cache instance
_semantic_cache: Optional[SemanticCache] = None


def get_semantic_cache() -> SemanticCache:
    """Get the global semantic cache instance."""
    global _semantic_cache
    if _semantic_cache is None:
        config = get_config()
        _semantic_cache = SemanticCache(
            similarity_threshold=0.85,
            max_entries=1000
        )
    return _semantic_cache
