"""Ollama model adapter with dynamic switching and resource management."""

import asyncio
import aiohttp
import json
from typing import Dict, Any, Optional, AsyncGenerator, List
from dataclasses import asdict

from .base import BaseModelAdapter, ModelRequest, ModelResponse, ModelType
from ..config import get_config
from ..utils.logging import get_logger
from ..utils.resource_monitor import get_resource_monitor, ResourceUsage
from ..utils.text_processing import estimate_tokens

logger = get_logger(__name__)


class ModelSwitcher:
    """Handles dynamic model switching based on complexity and resources."""

    def __init__(self, config):
        self.config = config
        self.models = config.models
        self.thresholds = config.resource_thresholds

        # RTX 3060 12GB optimized models
        self.rtx_3060_models = {
            "fast": "phi-3-mini-4k-instruct",  # 3.8B, 55-60 t/s
            "smart": "deepseek-coder-6.7b-instruct-q4",  # 6.7B, 42-48 t/s
            "expert": "codellama-13b-instruct-q4"  # 13B, 28-32 t/s
        }

        # Performance profiles for different models
        self.model_profiles = {
            "phi-3-mini-4k-instruct": {
                "vram_usage": 5.8,
                "tokens_per_sec": 57,
                "context_length": 16384,
                "batch_size": 4
            },
            "deepseek-coder-6.7b-instruct-q4": {
                "vram_usage": 8.2,
                "tokens_per_sec": 45,
                "context_length": 8192,
                "batch_size": 3
            },
            "codellama-13b-instruct-q4": {
                "vram_usage": 9.1,
                "tokens_per_sec": 30,
                "context_length": 4096,
                "batch_size": 2
            }
        }
        
    def select_model(self, task_complexity: float, available_ram_gb: float, 
                    available_vram_gb: Optional[float] = None) -> str:
        """
        Select the best model based on task complexity and available resources.
        
        Args:
            task_complexity: Complexity score between 0 and 1
            available_ram_gb: Available RAM in GB
            available_vram_gb: Available VRAM in GB (optional)
        
        Returns:
            Model name to use
        """
        # Check resource constraints first
        if available_ram_gb < 4:
            logger.warning(f"Low RAM ({available_ram_gb:.1f}GB), using fast model")
            return self.models.fast_model
        
        # Select based on complexity and resources
        if task_complexity < 0.3 and available_ram_gb < 8:
            return self.models.fast_model
        elif task_complexity < 0.7 and available_ram_gb >= 8:
            return self.models.smart_model
        elif available_ram_gb >= 12:
            return self.models.expert_model
        else:
            return self.models.smart_model
    
    def should_switch_model(self, current_model: str, usage: ResourceUsage) -> Optional[str]:
        """
        Determine if model should be switched based on resource usage.
        
        Args:
            current_model: Currently active model
            usage: Current resource usage
        
        Returns:
            New model name if switch is needed, None otherwise
        """
        ram_threshold_exceeded = usage.ram_percent > (self.thresholds.ram_fallback_threshold * 100)
        cpu_threshold_exceeded = usage.cpu_percent > (self.thresholds.cpu_fallback_threshold * 100)
        
        if ram_threshold_exceeded or cpu_threshold_exceeded:
            # Switch to a lighter model
            if current_model == self.models.expert_model:
                logger.info("High resource usage, switching from expert to smart model")
                return self.models.smart_model
            elif current_model == self.models.smart_model:
                logger.info("High resource usage, switching from smart to fast model")
                return self.models.fast_model
        
        return None


class OllamaAdapter(BaseModelAdapter):
    """Ollama model adapter with advanced features."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        if config is None:
            config = asdict(get_config())
        
        super().__init__(config)
        self.base_url = config.get('ollama_url', 'http://localhost:11434')
        self.current_model = config.get('model', 'codellama-7b-instruct-q4')
        self.switcher = ModelSwitcher(get_config())
        self.session: Optional[aiohttp.ClientSession] = None
        
        # Setup resource monitoring callback
        monitor = get_resource_monitor()
        monitor.add_callback('model_switcher', self._resource_callback)
        
    async def _get_session(self) -> aiohttp.ClientSession:
        """Get or create HTTP session."""
        if self.session is None or self.session.closed:
            timeout = aiohttp.ClientTimeout(total=300)  # 5 minutes
            self.session = aiohttp.ClientSession(timeout=timeout)
        return self.session
    
    async def _resource_callback(self, usage: ResourceUsage) -> None:
        """Callback for resource monitoring."""
        new_model = self.switcher.should_switch_model(self.current_model, usage)
        if new_model and new_model != self.current_model:
            await self.switch_model(new_model)
    
    async def _make_request(self, endpoint: str, data: Optional[Dict] = None, 
                          stream: bool = False) -> Any:
        """Make HTTP request to Ollama API."""
        session = await self._get_session()
        url = f"{self.base_url}/api/{endpoint}"
        
        try:
            if data:
                async with session.post(url, json=data) as response:
                    if stream:
                        return response
                    response.raise_for_status()
                    return await response.json()
            else:
                async with session.get(url) as response:
                    response.raise_for_status()
                    return await response.json()
        except aiohttp.ClientError as e:
            logger.error(f"Ollama API request failed: {e}")
            raise
    
    async def generate(self, request: ModelRequest) -> ModelResponse:
        """Generate a response from the model."""
        data = {
            'model': self.current_model,
            'prompt': request.prompt,
            'stream': False,
            'options': {}
        }
        
        if request.max_tokens:
            data['options']['num_predict'] = request.max_tokens
        if request.temperature is not None:
            data['options']['temperature'] = request.temperature
        if request.stop_sequences:
            data['options']['stop'] = request.stop_sequences
        
        try:
            response = await self._make_request('generate', data)
            
            return ModelResponse(
                content=response.get('response', ''),
                model_used=self.current_model,
                tokens_used=response.get('eval_count'),
                finish_reason=response.get('done_reason'),
                metadata={
                    'total_duration': response.get('total_duration'),
                    'load_duration': response.get('load_duration'),
                    'prompt_eval_count': response.get('prompt_eval_count'),
                    'eval_count': response.get('eval_count'),
                    'eval_duration': response.get('eval_duration')
                }
            )
        except Exception as e:
            logger.error(f"Generation failed: {e}")
            raise
    
    async def stream_generate(self, request: ModelRequest) -> AsyncGenerator[str, None]:
        """Generate a streaming response from the model."""
        data = {
            'model': self.current_model,
            'prompt': request.prompt,
            'stream': True,
            'options': {}
        }
        
        if request.max_tokens:
            data['options']['num_predict'] = request.max_tokens
        if request.temperature is not None:
            data['options']['temperature'] = request.temperature
        if request.stop_sequences:
            data['options']['stop'] = request.stop_sequences
        
        try:
            response = await self._make_request('generate', data, stream=True)
            
            async for line in response.content:
                if line:
                    try:
                        chunk = json.loads(line.decode('utf-8'))
                        if 'response' in chunk:
                            yield chunk['response']
                        if chunk.get('done', False):
                            break
                    except json.JSONDecodeError:
                        continue
        except Exception as e:
            logger.error(f"Streaming generation failed: {e}")
            raise
    
    async def is_available(self) -> bool:
        """Check if Ollama is available."""
        try:
            await self._make_request('tags')
            return True
        except Exception:
            return False
    
    async def get_model_info(self, model_name: str) -> Dict[str, Any]:
        """Get information about a specific model."""
        try:
            data = {'name': model_name}
            return await self._make_request('show', data)
        except Exception as e:
            logger.error(f"Failed to get model info for {model_name}: {e}")
            return {}
    
    async def list_models(self) -> List[str]:
        """List available models."""
        try:
            response = await self._make_request('tags')
            return [model['name'] for model in response.get('models', [])]
        except Exception as e:
            logger.error(f"Failed to list models: {e}")
            return []
    
    def estimate_tokens(self, text: str) -> int:
        """Estimate token count for text."""
        return estimate_tokens(text)
    
    async def switch_model(self, model_name: str) -> bool:
        """Switch to a different model."""
        try:
            # Check if model is available
            available_models = await self.list_models()
            if model_name not in available_models:
                logger.warning(f"Model {model_name} not available. Available: {available_models}")
                return False
            
            old_model = self.current_model
            self.current_model = model_name
            logger.info(f"Switched model from {old_model} to {model_name}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to switch to model {model_name}: {e}")
            return False
    
    async def select_optimal_model(self, task_complexity: float) -> str:
        """Select optimal model based on task complexity and current resources."""
        monitor = get_resource_monitor()
        usage = monitor.get_current_usage()
        
        # Calculate available resources
        total_ram = usage.ram_used_gb / (usage.ram_percent / 100)
        available_ram = total_ram - usage.ram_used_gb
        
        available_vram = None
        if usage.vram_used_gb and usage.vram_percent:
            total_vram = usage.vram_used_gb / (usage.vram_percent / 100)
            available_vram = total_vram - usage.vram_used_gb
        
        optimal_model = self.switcher.select_model(
            task_complexity, available_ram, available_vram
        )
        
        if optimal_model != self.current_model:
            await self.switch_model(optimal_model)
        
        return optimal_model
    
    async def close(self):
        """Close the adapter and cleanup resources."""
        if self.session and not self.session.closed:
            await self.session.close()
        
        # Remove resource monitoring callback
        monitor = get_resource_monitor()
        monitor.remove_callback('model_switcher')
