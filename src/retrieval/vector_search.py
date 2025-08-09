"""Vector-based search using ChromaDB and sentence transformers."""

import time
import numpy as np
from typing import List, Dict, Any, Optional
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings

from .base import BaseRetriever, Document, RetrievalResult, BaseReranker
from ..utils.logging import get_logger

logger = get_logger(__name__)


class ChromaRetriever(BaseRetriever):
    """Vector search using ChromaDB."""
    
    def __init__(self, 
                 collection_name: str = "code_chunks",
                 persist_directory: str = "./data/chroma_db",
                 embedding_model: str = "all-MiniLM-L6-v2"):
        
        self.collection_name = collection_name
        self.persist_directory = persist_directory
        self.embedding_model_name = embedding_model
        
        # Initialize ChromaDB
        self.client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(anonymized_telemetry=False)
        )
        
        # Initialize embedding model
        self.embedder = SentenceTransformer(embedding_model)
        
        # Get or create collection
        try:
            self.collection = self.client.get_collection(collection_name)
            logger.info(f"Loaded existing collection: {collection_name}")
        except Exception:
            self.collection = self.client.create_collection(
                name=collection_name,
                metadata={"description": "Code chunks for retrieval"}
            )
            logger.info(f"Created new collection: {collection_name}")
    
    def _embed_text(self, text: str) -> List[float]:
        """Generate embedding for text."""
        try:
            embedding = self.embedder.encode(text, convert_to_tensor=False)
            return embedding.tolist()
        except Exception as e:
            logger.error(f"Failed to embed text: {e}")
            return []
    
    async def index_document(self, document: Document) -> bool:
        """Index a single document."""
        try:
            embedding = self._embed_text(document.content)
            if not embedding:
                return False
            
            self.collection.add(
                documents=[document.content],
                metadatas=[document.metadata],
                ids=[document.id],
                embeddings=[embedding]
            )
            return True
            
        except Exception as e:
            logger.error(f"Failed to index document {document.id}: {e}")
            return False
    
    async def index_documents(self, documents: List[Document]) -> int:
        """Index multiple documents."""
        if not documents:
            return 0
        
        try:
            # Prepare data for batch insertion
            contents = [doc.content for doc in documents]
            metadatas = [doc.metadata for doc in documents]
            ids = [doc.id for doc in documents]
            
            # Generate embeddings in batch
            embeddings = self.embedder.encode(contents, convert_to_tensor=False)
            embeddings_list = [emb.tolist() for emb in embeddings]
            
            # Add to collection
            self.collection.add(
                documents=contents,
                metadatas=metadatas,
                ids=ids,
                embeddings=embeddings_list
            )
            
            logger.info(f"Indexed {len(documents)} documents")
            return len(documents)
            
        except Exception as e:
            logger.error(f"Failed to index documents: {e}")
            return 0
    
    async def search(self, query: str, limit: int = 10, **kwargs) -> RetrievalResult:
        """Search for documents."""
        start_time = time.time()
        
        try:
            # Generate query embedding
            query_embedding = self._embed_text(query)
            if not query_embedding:
                raise ValueError("Failed to generate query embedding")
            
            # Search in ChromaDB
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=limit,
                include=['documents', 'metadatas', 'distances']
            )
            
            documents = []
            if results['documents'] and results['documents'][0]:
                for i, (content, metadata, distance) in enumerate(zip(
                    results['documents'][0],
                    results['metadatas'][0],
                    results['distances'][0]
                )):
                    # Convert distance to similarity score (lower distance = higher similarity)
                    score = 1.0 / (1.0 + distance)
                    
                    doc = Document(
                        id=results['ids'][0][i],
                        content=content,
                        metadata={**metadata, 'vector_distance': distance},
                        score=score
                    )
                    documents.append(doc)
            
            retrieval_time = time.time() - start_time
            
            return RetrievalResult(
                documents=documents,
                query=query,
                total_found=len(documents),
                retrieval_time=retrieval_time,
                metadata={'retriever': 'chroma'}
            )
            
        except Exception as e:
            logger.error(f"Vector search failed: {e}")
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
            self.collection.delete(ids=[doc_id])
            return True
        except Exception as e:
            logger.error(f"Failed to delete document {doc_id}: {e}")
            return False
    
    async def clear_index(self) -> bool:
        """Clear all documents from the index."""
        try:
            # Delete the collection and recreate it
            self.client.delete_collection(self.collection_name)
            self.collection = self.client.create_collection(
                name=self.collection_name,
                metadata={"description": "Code chunks for retrieval"}
            )
            return True
        except Exception as e:
            logger.error(f"Failed to clear index: {e}")
            return False
    
    async def get_stats(self) -> Dict[str, Any]:
        """Get retriever statistics."""
        try:
            count = self.collection.count()
            return {
                'document_count': count,
                'embedding_model': self.embedding_model_name,
                'type': 'chroma'
            }
        except Exception as e:
            logger.error(f"Failed to get stats: {e}")
            return {'error': str(e)}


class CrossEncoderReranker(BaseReranker):
    """Cross-encoder reranker for improved relevance."""
    
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        try:
            from sentence_transformers import CrossEncoder
            self.model = CrossEncoder(model_name)
            self.model_name = model_name
            logger.info(f"Loaded cross-encoder: {model_name}")
        except ImportError:
            logger.warning("CrossEncoder not available, falling back to score-based reranking")
            self.model = None
            self.model_name = "fallback"
    
    async def rerank(self, query: str, documents: List[Document], 
                    top_k: int = 5) -> List[Document]:
        """Rerank documents based on query relevance."""
        if not documents:
            return documents
        
        if len(documents) <= top_k:
            return documents
        
        try:
            if self.model is not None:
                # Use cross-encoder for reranking
                pairs = [(query, doc.content) for doc in documents]
                scores = self.model.predict(pairs)
                
                # Sort by scores and take top_k
                scored_docs = list(zip(documents, scores))
                scored_docs.sort(key=lambda x: x[1], reverse=True)
                
                reranked_docs = []
                for doc, score in scored_docs[:top_k]:
                    doc.score = float(score)
                    doc.metadata['rerank_score'] = float(score)
                    reranked_docs.append(doc)
                
                return reranked_docs
            else:
                # Fallback: use existing scores
                sorted_docs = sorted(documents, key=lambda x: x.score or 0, reverse=True)
                return sorted_docs[:top_k]
                
        except Exception as e:
            logger.error(f"Reranking failed: {e}")
            # Fallback to original order
            return documents[:top_k]
