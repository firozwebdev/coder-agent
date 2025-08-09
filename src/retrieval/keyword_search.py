"""Keyword-based search using Whoosh and BM25."""

import time
import os
from pathlib import Path
from typing import List, Dict, Any, Optional
from whoosh import index
from whoosh.fields import Schema, TEXT, ID, STORED
from whoosh.qparser import QueryParser
from whoosh.query import Query
from rank_bm25 import BM25Okapi

from .base import BaseRetriever, Document, RetrievalResult
from ..utils.logging import get_logger

logger = get_logger(__name__)


class WhooshRetriever(BaseRetriever):
    """Keyword search using Whoosh full-text search."""
    
    def __init__(self, index_dir: str = "./data/whoosh_index"):
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.schema = Schema(
            id=ID(stored=True, unique=True),
            content=TEXT(stored=True),
            path=STORED(),
            chunk_id=STORED(),
            metadata=STORED()
        )
        self._index = None
        self._setup_index()
    
    def _setup_index(self):
        """Setup or open the Whoosh index."""
        try:
            if index.exists_in(str(self.index_dir)):
                self._index = index.open_dir(str(self.index_dir))
                logger.info("Opened existing Whoosh index")
            else:
                self._index = index.create_in(str(self.index_dir), self.schema)
                logger.info("Created new Whoosh index")
        except Exception as e:
            logger.error(f"Failed to setup Whoosh index: {e}")
            raise
    
    async def index_document(self, document: Document) -> bool:
        """Index a single document."""
        try:
            writer = self._index.writer()
            writer.add_document(
                id=document.id,
                content=document.content,
                path=document.metadata.get('path', ''),
                chunk_id=document.metadata.get('chunk_id', ''),
                metadata=str(document.metadata)
            )
            writer.commit()
            return True
        except Exception as e:
            logger.error(f"Failed to index document {document.id}: {e}")
            return False
    
    async def index_documents(self, documents: List[Document]) -> int:
        """Index multiple documents."""
        try:
            writer = self._index.writer()
            indexed_count = 0
            
            for doc in documents:
                try:
                    writer.add_document(
                        id=doc.id,
                        content=doc.content,
                        path=doc.metadata.get('path', ''),
                        chunk_id=doc.metadata.get('chunk_id', ''),
                        metadata=str(doc.metadata)
                    )
                    indexed_count += 1
                except Exception as e:
                    logger.warning(f"Failed to index document {doc.id}: {e}")
            
            writer.commit()
            logger.info(f"Indexed {indexed_count}/{len(documents)} documents")
            return indexed_count
            
        except Exception as e:
            logger.error(f"Failed to index documents: {e}")
            return 0
    
    async def search(self, query: str, limit: int = 10, **kwargs) -> RetrievalResult:
        """Search for documents."""
        start_time = time.time()
        
        try:
            with self._index.searcher() as searcher:
                parser = QueryParser("content", self._index.schema)
                parsed_query = parser.parse(query)
                
                results = searcher.search(parsed_query, limit=limit)
                
                documents = []
                for hit in results:
                    doc = Document(
                        id=hit['id'],
                        content=hit['content'],
                        metadata={
                            'path': hit.get('path', ''),
                            'chunk_id': hit.get('chunk_id', ''),
                            'whoosh_score': hit.score
                        },
                        score=hit.score
                    )
                    documents.append(doc)
                
                retrieval_time = time.time() - start_time
                
                return RetrievalResult(
                    documents=documents,
                    query=query,
                    total_found=len(results),
                    retrieval_time=retrieval_time,
                    metadata={'retriever': 'whoosh'}
                )
                
        except Exception as e:
            logger.error(f"Search failed: {e}")
            return RetrievalResult(
                documents=[],
                query=query,
                total_found=0,
                retrieval_time=time.time() - start_time,
                metadata={'error': str(e)}
            )
    
    async def delete_document(self, doc_id: str) -> bool:
        """Delete a document by ID."""
        try:
            writer = self._index.writer()
            writer.delete_by_term('id', doc_id)
            writer.commit()
            return True
        except Exception as e:
            logger.error(f"Failed to delete document {doc_id}: {e}")
            return False
    
    async def clear_index(self) -> bool:
        """Clear all documents from the index."""
        try:
            writer = self._index.writer()
            writer.commit(mergetype=index.CLEAR)
            return True
        except Exception as e:
            logger.error(f"Failed to clear index: {e}")
            return False
    
    async def get_stats(self) -> Dict[str, Any]:
        """Get retriever statistics."""
        try:
            with self._index.searcher() as searcher:
                doc_count = searcher.doc_count()
                return {
                    'document_count': doc_count,
                    'index_size_mb': self._get_index_size_mb(),
                    'type': 'whoosh'
                }
        except Exception as e:
            logger.error(f"Failed to get stats: {e}")
            return {'error': str(e)}
    
    def _get_index_size_mb(self) -> float:
        """Get index size in MB."""
        try:
            total_size = 0
            for file_path in self.index_dir.rglob('*'):
                if file_path.is_file():
                    total_size += file_path.stat().st_size
            return total_size / (1024 * 1024)
        except Exception:
            return 0.0


class BM25Retriever(BaseRetriever):
    """BM25-based retrieval for fast keyword matching."""
    
    def __init__(self):
        self.documents: List[Document] = []
        self.bm25: Optional[BM25Okapi] = None
        self._tokenized_docs: List[List[str]] = []
    
    def _tokenize(self, text: str) -> List[str]:
        """Simple tokenization."""
        return text.lower().split()
    
    def _rebuild_index(self):
        """Rebuild BM25 index."""
        if self.documents:
            self._tokenized_docs = [
                self._tokenize(doc.content) for doc in self.documents
            ]
            self.bm25 = BM25Okapi(self._tokenized_docs)
    
    async def index_document(self, document: Document) -> bool:
        """Index a single document."""
        try:
            self.documents.append(document)
            self._rebuild_index()
            return True
        except Exception as e:
            logger.error(f"Failed to index document {document.id}: {e}")
            return False
    
    async def index_documents(self, documents: List[Document]) -> int:
        """Index multiple documents."""
        try:
            self.documents.extend(documents)
            self._rebuild_index()
            return len(documents)
        except Exception as e:
            logger.error(f"Failed to index documents: {e}")
            return 0
    
    async def search(self, query: str, limit: int = 10, **kwargs) -> RetrievalResult:
        """Search for documents."""
        start_time = time.time()
        
        if not self.bm25 or not self.documents:
            return RetrievalResult(
                documents=[],
                query=query,
                total_found=0,
                retrieval_time=time.time() - start_time,
                metadata={'error': 'No documents indexed'}
            )
        
        try:
            tokenized_query = self._tokenize(query)
            scores = self.bm25.get_scores(tokenized_query)
            
            # Get top documents
            top_indices = sorted(
                range(len(scores)), 
                key=lambda i: scores[i], 
                reverse=True
            )[:limit]
            
            documents = []
            for idx in top_indices:
                if scores[idx] > 0:  # Only include documents with positive scores
                    doc = self.documents[idx]
                    doc.score = scores[idx]
                    doc.metadata['bm25_score'] = scores[idx]
                    documents.append(doc)
            
            retrieval_time = time.time() - start_time
            
            return RetrievalResult(
                documents=documents,
                query=query,
                total_found=len(documents),
                retrieval_time=retrieval_time,
                metadata={'retriever': 'bm25'}
            )
            
        except Exception as e:
            logger.error(f"BM25 search failed: {e}")
            return RetrievalResult(
                documents=[],
                query=query,
                total_found=0,
                retrieval_time=time.time() - start_time,
                metadata={'error': str(e)}
            )
    
    async def delete_document(self, doc_id: str) -> bool:
        """Delete a document by ID."""
        try:
            self.documents = [doc for doc in self.documents if doc.id != doc_id]
            self._rebuild_index()
            return True
        except Exception as e:
            logger.error(f"Failed to delete document {doc_id}: {e}")
            return False
    
    async def clear_index(self) -> bool:
        """Clear all documents from the index."""
        try:
            self.documents.clear()
            self._tokenized_docs.clear()
            self.bm25 = None
            return True
        except Exception as e:
            logger.error(f"Failed to clear index: {e}")
            return False
    
    async def get_stats(self) -> Dict[str, Any]:
        """Get retriever statistics."""
        return {
            'document_count': len(self.documents),
            'type': 'bm25',
            'index_built': self.bm25 is not None
        }
