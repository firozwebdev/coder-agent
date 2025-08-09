"""Base model interface and types."""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, AsyncGenerator, List
from dataclasses import dataclass
from enum import Enum


class ModelType(Enum):
    """Model types for different use cases."""
    FAST = "fast"
    SMART = "smart"
    EXPERT = "expert"


@dataclass
class ModelResponse:
    """Response from a model."""
    content: str
    model_used: str
    tokens_used: Optional[int] = None
    finish_reason: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None


@dataclass
class ModelRequest:
    """Request to a model."""
    prompt: str
    max_tokens: Optional[int] = None
    temperature: Optional[float] = None
    stop_sequences: Optional[List[str]] = None
    stream: bool = False
    metadata: Optional[Dict[str, Any]] = None


class BaseModelAdapter(ABC):
    """Base class for model adapters."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.current_model: Optional[str] = None
        
    @abstractmethod
    async def generate(self, request: ModelRequest) -> ModelResponse:
        """Generate a response from the model."""
        pass
    
    @abstractmethod
    async def stream_generate(self, request: ModelRequest) -> AsyncGenerator[str, None]:
        """Generate a streaming response from the model."""
        pass
    
    @abstractmethod
    async def is_available(self) -> bool:
        """Check if the model is available."""
        pass
    
    @abstractmethod
    async def get_model_info(self, model_name: str) -> Dict[str, Any]:
        """Get information about a specific model."""
        pass
    
    @abstractmethod
    async def list_models(self) -> List[str]:
        """List available models."""
        pass
    
    @abstractmethod
    def estimate_tokens(self, text: str) -> int:
        """Estimate token count for text."""
        pass
    
    @abstractmethod
    async def switch_model(self, model_name: str) -> bool:
        """Switch to a different model."""
        pass
