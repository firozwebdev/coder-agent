"""Base classes for memory management."""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from datetime import datetime
from enum import Enum


class MemoryType(Enum):
    """Types of memory entries."""
    USER_MESSAGE = "user_message"
    ASSISTANT_MESSAGE = "assistant_message"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    SYSTEM_EVENT = "system_event"
    SUMMARY = "summary"


@dataclass
class MemoryEntry:
    """A single memory entry."""
    id: str
    content: str
    memory_type: MemoryType
    timestamp: datetime
    metadata: Dict[str, Any]
    importance: float = 0.5  # 0.0 to 1.0
    embedding: Optional[List[float]] = None
    compressed: bool = False


@dataclass
class MemoryQuery:
    """Query for memory retrieval."""
    query: str
    memory_types: Optional[List[MemoryType]] = None
    time_range: Optional[tuple] = None  # (start_time, end_time)
    importance_threshold: float = 0.0
    limit: int = 10


@dataclass
class MemoryResult:
    """Result from memory query."""
    entries: List[MemoryEntry]
    total_found: int
    query_time: float
    metadata: Optional[Dict[str, Any]] = None


class BaseMemoryManager(ABC):
    """Base class for memory management."""
    
    @abstractmethod
    async def add_memory(self, entry: MemoryEntry) -> bool:
        """Add a memory entry."""
        pass
    
    @abstractmethod
    async def query_memories(self, query: MemoryQuery) -> MemoryResult:
        """Query memories based on criteria."""
        pass
    
    @abstractmethod
    async def get_recent_memories(self, limit: int = 10) -> List[MemoryEntry]:
        """Get recent memories."""
        pass
    
    @abstractmethod
    async def compress_memories(self, entries: List[MemoryEntry]) -> MemoryEntry:
        """Compress multiple memories into a summary."""
        pass
    
    @abstractmethod
    async def delete_memory(self, memory_id: str) -> bool:
        """Delete a memory entry."""
        pass
    
    @abstractmethod
    async def clear_memories(self) -> bool:
        """Clear all memories."""
        pass
    
    @abstractmethod
    async def get_stats(self) -> Dict[str, Any]:
        """Get memory statistics."""
        pass
