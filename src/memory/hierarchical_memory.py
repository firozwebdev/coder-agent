"""Hierarchical memory management with compression and differential encoding."""

import asyncio
import time
import uuid
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional
from collections import deque
from sentence_transformers import SentenceTransformer

from .base import BaseMemoryManager, MemoryEntry, MemoryQuery, MemoryResult, MemoryType
from ..config import get_config
from ..utils.logging import get_logger
from ..utils.text_processing import extract_code_blocks, remove_code_blocks, estimate_tokens

logger = get_logger(__name__)


class HierarchicalMemoryManager(BaseMemoryManager):
    """
    Hierarchical memory with three levels:
    1. Short-term: Recent interactions (kept verbatim)
    2. Medium-term: Important events + summaries
    3. Long-term: Compressed summaries
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        if config is None:
            config = get_config().memory
        else:
            config = type('Config', (), config)()
        
        self.config = config
        
        # Memory stores
        self.short_term: deque = deque(maxlen=config.short_term_limit)
        self.medium_term: List[MemoryEntry] = []
        self.long_term: List[MemoryEntry] = []
        
        # Embedding model for semantic search
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
        
        # Compression counter
        self.compression_counter = 0
        
        # Model adapter for summarization (will be injected)
        self.model_adapter = None
    
    def set_model_adapter(self, model_adapter):
        """Set the model adapter for summarization."""
        self.model_adapter = model_adapter
    
    def _generate_id(self) -> str:
        """Generate a unique ID for memory entries."""
        return str(uuid.uuid4())
    
    def _calculate_importance(self, entry: MemoryEntry) -> float:
        """
        Calculate importance score for a memory entry.
        
        Factors:
        - Code blocks (higher importance)
        - Error messages (higher importance)
        - Tool calls (medium importance)
        - Length (longer = more important)
        - Recency (more recent = slightly more important)
        """
        content = entry.content.lower()
        score = 0.5  # Base score
        
        # Code blocks increase importance
        code_blocks = extract_code_blocks(entry.content)
        if code_blocks:
            score += min(len(code_blocks) * 0.1, 0.3)
        
        # Error-related content
        error_keywords = ['error', 'exception', 'failed', 'bug', 'issue']
        if any(keyword in content for keyword in error_keywords):
            score += 0.2
        
        # Tool calls and results
        if entry.memory_type in [MemoryType.TOOL_CALL, MemoryType.TOOL_RESULT]:
            score += 0.15
        
        # Length factor (longer content is often more important)
        length_factor = min(len(entry.content) / 1000, 0.2)
        score += length_factor
        
        # Recency factor (slight boost for recent entries)
        hours_old = (datetime.now() - entry.timestamp).total_seconds() / 3600
        recency_factor = max(0, 0.1 - (hours_old / 24 * 0.1))
        score += recency_factor
        
        return min(score, 1.0)
    
    def _embed_content(self, content: str) -> List[float]:
        """Generate embedding for content."""
        try:
            embedding = self.embedder.encode(content, convert_to_tensor=False)
            return embedding.tolist()
        except Exception as e:
            logger.error(f"Failed to embed content: {e}")
            return []
    
    async def add_memory(self, entry: MemoryEntry) -> bool:
        """Add a memory entry to the appropriate level."""
        try:
            # Generate ID if not provided
            if not entry.id:
                entry.id = self._generate_id()
            
            # Calculate importance
            entry.importance = self._calculate_importance(entry)
            
            # Generate embedding
            entry.embedding = self._embed_content(entry.content)
            
            # Add to short-term memory
            self.short_term.append(entry)
            
            # Check if we need to compress
            self.compression_counter += 1
            if self.compression_counter >= self.config.compress_every:
                await self._compress_short_term()
                self.compression_counter = 0
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to add memory: {e}")
            return False
    
    async def _compress_short_term(self):
        """Compress old short-term memories to medium-term."""
        if len(self.short_term) < 2:
            return
        
        # Move high-importance entries to medium-term as-is
        # Compress low-importance entries
        to_compress = []
        to_keep_verbatim = []
        
        # Take older entries for compression (leave recent ones in short-term)
        entries_to_process = list(self.short_term)[:-2]  # Keep last 2 in short-term
        
        for entry in entries_to_process:
            if entry.importance > 0.7:
                to_keep_verbatim.append(entry)
            else:
                to_compress.append(entry)
        
        # Move high-importance entries to medium-term
        self.medium_term.extend(to_keep_verbatim)
        
        # Compress low-importance entries
        if to_compress and self.model_adapter:
            compressed_entry = await self.compress_memories(to_compress)
            if compressed_entry:
                self.medium_term.append(compressed_entry)
        
        # Remove processed entries from short-term
        for entry in entries_to_process:
            if entry in self.short_term:
                self.short_term.remove(entry)
        
        # Check medium-term size and compress to long-term if needed
        if len(self.medium_term) > self.config.max_memory_items:
            await self._compress_medium_term()
    
    async def _compress_medium_term(self):
        """Compress old medium-term memories to long-term."""
        if len(self.medium_term) <= self.config.max_memory_items // 2:
            return
        
        # Sort by timestamp and take older half
        sorted_entries = sorted(self.medium_term, key=lambda x: x.timestamp)
        to_compress = sorted_entries[:len(sorted_entries) // 2]
        to_keep = sorted_entries[len(sorted_entries) // 2:]
        
        # Compress old entries
        if to_compress and self.model_adapter:
            compressed_entry = await self.compress_memories(to_compress)
            if compressed_entry:
                self.long_term.append(compressed_entry)
        
        # Keep newer entries in medium-term
        self.medium_term = to_keep
    
    async def compress_memories(self, entries: List[MemoryEntry]) -> Optional[MemoryEntry]:
        """Compress multiple memories into a summary using differential encoding."""
        if not entries or not self.model_adapter:
            return None
        
        try:
            # Separate code blocks from natural language
            all_code_blocks = []
            natural_language_parts = []
            
            for entry in entries:
                code_blocks = extract_code_blocks(entry.content)
                all_code_blocks.extend(code_blocks)
                
                # Remove code blocks and keep natural language
                text_only = remove_code_blocks(entry.content)
                if text_only.strip():
                    natural_language_parts.append(f"[{entry.timestamp}] {text_only}")
            
            # Compress natural language while preserving code
            text_to_compress = "\n\n".join(natural_language_parts)
            
            if text_to_compress.strip():
                from ..models.base import ModelRequest
                
                prompt = f"""Summarize this developer discussion keeping ALL technical details and code references:

{text_to_compress}

Provide a concise summary that preserves:
- Key decisions made
- Problems encountered and solutions
- Important technical details
- File names and function names mentioned

Summary:"""
                
                request = ModelRequest(
                    prompt=prompt,
                    max_tokens=self.config.summary_max_tokens,
                    temperature=0.1
                )
                
                response = await self.model_adapter.generate(request)
                compressed_text = response.content.strip()
            else:
                compressed_text = "Code-only interaction"
            
            # Combine compressed text with preserved code blocks
            if all_code_blocks:
                code_section = "\n\nRelevant Code:\n" + "\n\n".join([
                    f"```{block['language']}\n{block['code']}\n```" 
                    for block in all_code_blocks
                ])
                final_content = compressed_text + code_section
            else:
                final_content = compressed_text
            
            # Create compressed memory entry
            compressed_entry = MemoryEntry(
                id=self._generate_id(),
                content=final_content,
                memory_type=MemoryType.SUMMARY,
                timestamp=datetime.now(),
                metadata={
                    'compressed_from': [entry.id for entry in entries],
                    'original_count': len(entries),
                    'time_range': (
                        min(entry.timestamp for entry in entries),
                        max(entry.timestamp for entry in entries)
                    )
                },
                importance=max(entry.importance for entry in entries),
                compressed=True
            )
            
            # Generate embedding for compressed entry
            compressed_entry.embedding = self._embed_content(final_content)
            
            logger.info(f"Compressed {len(entries)} memories into summary")
            return compressed_entry
            
        except Exception as e:
            logger.error(f"Failed to compress memories: {e}")
            return None
    
    async def query_memories(self, query: MemoryQuery) -> MemoryResult:
        """Query memories across all levels using semantic search."""
        start_time = time.time()
        
        try:
            # Generate query embedding
            query_embedding = self._embed_content(query.query)
            
            # Collect all memories
            all_memories = []
            all_memories.extend(self.short_term)
            all_memories.extend(self.medium_term)
            all_memories.extend(self.long_term)
            
            # Filter by criteria
            filtered_memories = []
            for memory in all_memories:
                # Filter by type
                if query.memory_types and memory.memory_type not in query.memory_types:
                    continue
                
                # Filter by time range
                if query.time_range:
                    start_time_filter, end_time_filter = query.time_range
                    if not (start_time_filter <= memory.timestamp <= end_time_filter):
                        continue
                
                # Filter by importance
                if memory.importance < query.importance_threshold:
                    continue
                
                filtered_memories.append(memory)
            
            # Calculate semantic similarity scores
            scored_memories = []
            for memory in filtered_memories:
                if memory.embedding and query_embedding:
                    # Calculate cosine similarity
                    import numpy as np
                    
                    mem_emb = np.array(memory.embedding)
                    query_emb = np.array(query_embedding)
                    
                    similarity = np.dot(mem_emb, query_emb) / (
                        np.linalg.norm(mem_emb) * np.linalg.norm(query_emb)
                    )
                    
                    scored_memories.append((memory, similarity))
                else:
                    # Fallback to text matching
                    text_score = 0.5 if query.query.lower() in memory.content.lower() else 0.1
                    scored_memories.append((memory, text_score))
            
            # Sort by similarity and take top results
            scored_memories.sort(key=lambda x: x[1], reverse=True)
            top_memories = [mem for mem, score in scored_memories[:query.limit]]
            
            query_time = time.time() - start_time
            
            return MemoryResult(
                entries=top_memories,
                total_found=len(scored_memories),
                query_time=query_time,
                metadata={
                    'short_term_count': len(self.short_term),
                    'medium_term_count': len(self.medium_term),
                    'long_term_count': len(self.long_term)
                }
            )
            
        except Exception as e:
            logger.error(f"Memory query failed: {e}")
            return MemoryResult(
                entries=[],
                total_found=0,
                query_time=time.time() - start_time,
                metadata={'error': str(e)}
            )
    
    async def get_recent_memories(self, limit: int = 10) -> List[MemoryEntry]:
        """Get recent memories from short-term and medium-term."""
        recent_memories = []
        
        # Add from short-term (most recent)
        recent_memories.extend(reversed(list(self.short_term)))
        
        # Add from medium-term if needed
        if len(recent_memories) < limit:
            sorted_medium = sorted(self.medium_term, key=lambda x: x.timestamp, reverse=True)
            recent_memories.extend(sorted_medium[:limit - len(recent_memories)])
        
        return recent_memories[:limit]
    
    async def delete_memory(self, memory_id: str) -> bool:
        """Delete a memory entry by ID."""
        try:
            # Check short-term
            for memory in list(self.short_term):
                if memory.id == memory_id:
                    self.short_term.remove(memory)
                    return True
            
            # Check medium-term
            for i, memory in enumerate(self.medium_term):
                if memory.id == memory_id:
                    del self.medium_term[i]
                    return True
            
            # Check long-term
            for i, memory in enumerate(self.long_term):
                if memory.id == memory_id:
                    del self.long_term[i]
                    return True
            
            return False
            
        except Exception as e:
            logger.error(f"Failed to delete memory {memory_id}: {e}")
            return False
    
    async def clear_memories(self) -> bool:
        """Clear all memories."""
        try:
            self.short_term.clear()
            self.medium_term.clear()
            self.long_term.clear()
            self.compression_counter = 0
            return True
        except Exception as e:
            logger.error(f"Failed to clear memories: {e}")
            return False
    
    async def get_stats(self) -> Dict[str, Any]:
        """Get memory statistics."""
        total_memories = len(self.short_term) + len(self.medium_term) + len(self.long_term)
        
        # Calculate total content size
        total_chars = sum(
            len(memory.content) 
            for memory in list(self.short_term) + self.medium_term + self.long_term
        )
        
        return {
            'total_memories': total_memories,
            'short_term_count': len(self.short_term),
            'medium_term_count': len(self.medium_term),
            'long_term_count': len(self.long_term),
            'total_content_chars': total_chars,
            'estimated_tokens': total_chars // 4,
            'compression_counter': self.compression_counter,
            'type': 'hierarchical'
        }
