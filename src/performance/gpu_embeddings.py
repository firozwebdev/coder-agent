"""GPU-accelerated embeddings for faster retrieval on RTX 3060."""

import time
import torch
from typing import List, Optional, Dict, Any
import numpy as np
from sentence_transformers import SentenceTransformer

from ..utils.logging import get_logger
from ..config import get_config

logger = get_logger(__name__)


class GPUEmbeddingManager:
    """Manages GPU-accelerated embeddings with RTX 3060 optimizations."""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", 
                 device: Optional[str] = None,
                 batch_size: int = 32):
        
        self.model_name = model_name
        self.batch_size = batch_size
        
        # Auto-detect device
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
                # RTX 3060 specific optimizations
                if torch.cuda.get_device_name(0).lower().find("3060") != -1:
                    logger.info("RTX 3060 detected - applying optimizations")
                    self.batch_size = min(batch_size, 64)  # Optimal for 3060
                    torch.backends.cuda.enable_flash_sdp(True)
            else:
                device = "cpu"
                logger.warning("CUDA not available, falling back to CPU")
        
        self.device = device
        
        # Initialize model
        self.model = None
        self.model_loaded = False
        self._load_model()
        
        # Performance tracking
        self.total_embeddings = 0
        self.total_time = 0.0
        self.gpu_memory_peak = 0.0
    
    def _load_model(self):
        """Load the embedding model with optimizations."""
        try:
            logger.info(f"Loading embedding model: {self.model_name} on {self.device}")
            
            # Load model
            self.model = SentenceTransformer(self.model_name, device=self.device)
            
            # RTX 3060 specific optimizations
            if self.device == "cuda":
                # Enable mixed precision for faster inference
                self.model.half()  # Use FP16
                
                # Optimize for inference
                self.model.eval()
                torch.backends.cudnn.benchmark = True
                
                # Set memory allocation strategy
                torch.cuda.empty_cache()
                
                logger.info("GPU optimizations applied")
            
            self.model_loaded = True
            logger.info(f"Embedding model loaded successfully on {self.device}")
            
        except Exception as e:
            logger.error(f"Failed to load embedding model: {e}")
            # Fallback to CPU
            if self.device == "cuda":
                logger.info("Falling back to CPU")
                self.device = "cpu"
                self.model = SentenceTransformer(self.model_name, device="cpu")
                self.model_loaded = True
            else:
                raise
    
    def encode_single(self, text: str) -> List[float]:
        """Encode a single text into embedding."""
        if not self.model_loaded:
            raise RuntimeError("Model not loaded")
        
        start_time = time.time()
        
        try:
            # Encode with optimizations
            with torch.no_grad():
                if self.device == "cuda":
                    # Use autocast for mixed precision
                    with torch.cuda.amp.autocast():
                        embedding = self.model.encode(text, convert_to_tensor=False)
                else:
                    embedding = self.model.encode(text, convert_to_tensor=False)
            
            # Convert to list
            if isinstance(embedding, torch.Tensor):
                embedding = embedding.cpu().numpy()
            
            embedding_list = embedding.tolist()
            
            # Update metrics
            self.total_embeddings += 1
            self.total_time += time.time() - start_time
            
            if self.device == "cuda":
                current_memory = torch.cuda.memory_allocated() / 1024**3  # GB
                self.gpu_memory_peak = max(self.gpu_memory_peak, current_memory)
            
            return embedding_list
            
        except Exception as e:
            logger.error(f"Encoding failed: {e}")
            raise
    
    def encode_batch(self, texts: List[str]) -> List[List[float]]:
        """Encode multiple texts in batch for efficiency."""
        if not self.model_loaded:
            raise RuntimeError("Model not loaded")
        
        if not texts:
            return []
        
        start_time = time.time()
        
        try:
            # Process in batches to manage memory
            all_embeddings = []
            
            for i in range(0, len(texts), self.batch_size):
                batch = texts[i:i + self.batch_size]
                
                with torch.no_grad():
                    if self.device == "cuda":
                        # Use autocast for mixed precision
                        with torch.cuda.amp.autocast():
                            batch_embeddings = self.model.encode(
                                batch, 
                                convert_to_tensor=False,
                                show_progress_bar=False
                            )
                    else:
                        batch_embeddings = self.model.encode(
                            batch, 
                            convert_to_tensor=False,
                            show_progress_bar=False
                        )
                
                # Convert to list format
                if isinstance(batch_embeddings, torch.Tensor):
                    batch_embeddings = batch_embeddings.cpu().numpy()
                
                batch_list = batch_embeddings.tolist()
                all_embeddings.extend(batch_list)
                
                # Clear GPU cache between batches
                if self.device == "cuda":
                    torch.cuda.empty_cache()
            
            # Update metrics
            self.total_embeddings += len(texts)
            self.total_time += time.time() - start_time
            
            if self.device == "cuda":
                current_memory = torch.cuda.memory_allocated() / 1024**3  # GB
                self.gpu_memory_peak = max(self.gpu_memory_peak, current_memory)
            
            logger.debug(f"Encoded {len(texts)} texts in {time.time() - start_time:.3f}s")
            
            return all_embeddings
            
        except Exception as e:
            logger.error(f"Batch encoding failed: {e}")
            raise
    
    def calculate_similarity_batch(self, query_embedding: List[float], 
                                  doc_embeddings: List[List[float]]) -> List[float]:
        """Calculate cosine similarity between query and multiple documents on GPU."""
        if not doc_embeddings:
            return []
        
        try:
            # Convert to tensors
            query_tensor = torch.tensor(query_embedding, device=self.device, dtype=torch.float16 if self.device == "cuda" else torch.float32)
            doc_tensor = torch.tensor(doc_embeddings, device=self.device, dtype=torch.float16 if self.device == "cuda" else torch.float32)
            
            # Calculate cosine similarity on GPU
            with torch.no_grad():
                # Normalize vectors
                query_norm = torch.nn.functional.normalize(query_tensor, p=2, dim=0)
                doc_norm = torch.nn.functional.normalize(doc_tensor, p=2, dim=1)
                
                # Calculate similarities
                similarities = torch.matmul(doc_norm, query_norm)
                
                # Convert back to CPU and list
                similarities_list = similarities.cpu().float().tolist()
            
            return similarities_list
            
        except Exception as e:
            logger.error(f"GPU similarity calculation failed: {e}")
            # Fallback to CPU calculation
            return self._calculate_similarity_cpu(query_embedding, doc_embeddings)
    
    def _calculate_similarity_cpu(self, query_embedding: List[float], 
                                 doc_embeddings: List[List[float]]) -> List[float]:
        """Fallback CPU similarity calculation."""
        query_vec = np.array(query_embedding)
        similarities = []
        
        for doc_emb in doc_embeddings:
            doc_vec = np.array(doc_emb)
            
            # Cosine similarity
            dot_product = np.dot(query_vec, doc_vec)
            norm_query = np.linalg.norm(query_vec)
            norm_doc = np.linalg.norm(doc_vec)
            
            if norm_query == 0 or norm_doc == 0:
                similarity = 0.0
            else:
                similarity = dot_product / (norm_query * norm_doc)
            
            similarities.append(float(similarity))
        
        return similarities
    
    def warm_up(self):
        """Warm up the model with dummy data."""
        logger.info("Warming up embedding model...")
        
        dummy_texts = [
            "This is a test sentence for warming up the model.",
            "Another test sentence to ensure the model is ready.",
            "Final warm-up sentence for optimal performance."
        ]
        
        try:
            # Warm up with batch encoding
            self.encode_batch(dummy_texts)
            
            # Clear any cached memory
            if self.device == "cuda":
                torch.cuda.empty_cache()
            
            logger.info("Model warm-up completed")
            
        except Exception as e:
            logger.warning(f"Model warm-up failed: {e}")
    
    def get_memory_usage(self) -> Dict[str, float]:
        """Get current GPU memory usage."""
        if self.device == "cuda" and torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated() / 1024**3  # GB
            reserved = torch.cuda.memory_reserved() / 1024**3   # GB
            total = torch.cuda.get_device_properties(0).total_memory / 1024**3  # GB
            
            return {
                "allocated_gb": allocated,
                "reserved_gb": reserved,
                "total_gb": total,
                "utilization_percent": (allocated / total) * 100
            }
        else:
            return {"allocated_gb": 0, "reserved_gb": 0, "total_gb": 0, "utilization_percent": 0}
    
    def get_performance_stats(self) -> Dict[str, Any]:
        """Get performance statistics."""
        avg_time_per_embedding = self.total_time / max(self.total_embeddings, 1)
        embeddings_per_second = 1.0 / max(avg_time_per_embedding, 0.001)
        
        stats = {
            "total_embeddings": self.total_embeddings,
            "total_time_seconds": self.total_time,
            "avg_time_per_embedding": avg_time_per_embedding,
            "embeddings_per_second": embeddings_per_second,
            "device": self.device,
            "model_name": self.model_name,
            "batch_size": self.batch_size,
            "gpu_memory_peak_gb": self.gpu_memory_peak
        }
        
        # Add current memory usage
        stats.update(self.get_memory_usage())
        
        return stats
    
    def optimize_for_rtx3060(self):
        """Apply RTX 3060 specific optimizations."""
        if self.device == "cuda" and self.model_loaded:
            try:
                # Set optimal batch size for 3060
                self.batch_size = 48
                
                # Enable tensor core optimizations
                torch.backends.cuda.enable_flash_sdp(True)
                torch.backends.cudnn.allow_tf32 = True
                torch.backends.cuda.matmul.allow_tf32 = True
                
                # Set memory allocation strategy
                torch.cuda.set_per_process_memory_fraction(0.8)  # Use 80% of VRAM
                
                logger.info("RTX 3060 optimizations applied")
                
            except Exception as e:
                logger.warning(f"Failed to apply RTX 3060 optimizations: {e}")
    
    def cleanup(self):
        """Cleanup GPU resources."""
        if self.device == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        
        logger.info("GPU resources cleaned up")


# Global GPU embedding manager
_gpu_embedder: Optional[GPUEmbeddingManager] = None


def get_gpu_embedder() -> GPUEmbeddingManager:
    """Get the global GPU embedding manager instance."""
    global _gpu_embedder
    if _gpu_embedder is None:
        config = get_config()
        _gpu_embedder = GPUEmbeddingManager(
            model_name=config.retrieval.embedding_model,
            batch_size=32
        )
        # Apply RTX 3060 optimizations if detected
        _gpu_embedder.optimize_for_rtx3060()
        _gpu_embedder.warm_up()
    return _gpu_embedder
