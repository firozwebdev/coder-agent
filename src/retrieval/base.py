"""Base classes for retrieval system."""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
from dataclasses import dataclass


@dataclass
class Document:
    """Document representation."""
    id: str
    content: str
    metadata: Dict[str, Any]
    score: Optional[float] = None


@dataclass
class RetrievalResult:
    """Result from retrieval operation."""
    documents: List[Document]
    query: str
    total_found: int
    retrieval_time: float
    metadata: Optional[Dict[str, Any]] = None


class BaseRetriever(ABC):
    """Base class for retrievers."""
    
    @abstractmethod
    async def index_document(self, document: Document) -> bool:
        """Index a single document."""
        pass
    
    @abstractmethod
    async def index_documents(self, documents: List[Document]) -> int:
        """Index multiple documents. Returns number of successfully indexed documents."""
        pass
    
    @abstractmethod
    async def search(self, query: str, limit: int = 10, **kwargs) -> RetrievalResult:
        """Search for documents."""
        pass
    
    @abstractmethod
    async def delete_document(self, doc_id: str) -> bool:
        """Delete a document by ID."""
        pass
    
    @abstractmethod
    async def clear_index(self) -> bool:
        """Clear all documents from the index."""
        pass
    
    @abstractmethod
    async def get_stats(self) -> Dict[str, Any]:
        """Get retriever statistics."""
        pass


class BaseReranker(ABC):
    """Base class for rerankers."""
    
    @abstractmethod
    async def rerank(self, query: str, documents: List[Document], 
                    top_k: int = 5) -> List[Document]:
        """Rerank documents based on query relevance."""
        pass
