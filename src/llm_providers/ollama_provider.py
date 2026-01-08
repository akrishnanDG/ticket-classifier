"""Ollama LLM Provider implementation."""

import asyncio
from typing import Optional

from loguru import logger

from .base import LLMProvider, LLMConfig
from src.utils.retry import retry_with_backoff, RetryConfig


# Retry config for Ollama - local so shorter delays
OLLAMA_RETRY_CONFIG = RetryConfig(
    max_retries=2,
    base_delay=1.0,
    max_delay=10.0,
    retryable_exceptions=(ConnectionError, TimeoutError, OSError, Exception),
)

# Default timeout for Ollama requests (seconds)
DEFAULT_TIMEOUT = 120


class OllamaProvider(LLMProvider):
    """Ollama provider for local LLM inference."""
    
    DEFAULT_MODEL = "llama3.2"
    DEFAULT_BASE_URL = "http://localhost:11434"
    
    def __init__(self, config: Optional[LLMConfig] = None, timeout: int = DEFAULT_TIMEOUT):
        if config is None:
            config = LLMConfig(
                model=self.DEFAULT_MODEL,
                base_url=self.DEFAULT_BASE_URL,
            )
        super().__init__(config)
        self._client = None
        self.timeout = timeout
    
    def _validate_config(self) -> None:
        """Validate Ollama-specific configuration."""
        if not self.config.base_url:
            self.config.base_url = self.DEFAULT_BASE_URL
        if not self.config.model:
            self.config.model = self.DEFAULT_MODEL
    
    def _get_client(self):
        """Lazy initialization of Ollama client."""
        if self._client is None:
            try:
                import ollama
                
                # Build client kwargs
                client_kwargs = {
                    "host": self.config.base_url,
                    "timeout": self.timeout,
                }
                
                # Add auth headers if API key provided (for remote/hosted Ollama)
                if self.config.api_key:
                    client_kwargs["headers"] = {
                        "Authorization": f"Bearer {self.config.api_key}"
                    }
                
                self._client = ollama.Client(**client_kwargs)
            except ImportError:
                raise ImportError("Please install ollama: pip install ollama")
        return self._client
    
    def _get_async_client(self):
        """Get async Ollama client."""
        try:
            import ollama
            
            # Build client kwargs
            client_kwargs = {
                "host": self.config.base_url,
                "timeout": self.timeout,
            }
            
            # Add auth headers if API key provided (for remote/hosted Ollama)
            if self.config.api_key:
                client_kwargs["headers"] = {
                    "Authorization": f"Bearer {self.config.api_key}"
                }
            
            return ollama.AsyncClient(**client_kwargs)
        except ImportError:
            raise ImportError("Please install ollama: pip install ollama")
    
    def health_check(self) -> dict:
        """
        Check if Ollama is running and the model is available.
        
        Returns:
            dict with 'healthy' bool and 'message' string
        """
        try:
            client = self._get_client()
            # Try to list models
            models = client.list()
            model_names = [m.get('name', m.get('model', '')) for m in models.get('models', [])]
            
            # Check if our model is available
            model_available = any(
                self.config.model in name or name.startswith(self.config.model)
                for name in model_names
            )
            
            if model_available:
                return {
                    "healthy": True,
                    "message": f"Ollama running, model '{self.config.model}' available",
                    "models": model_names,
                }
            else:
                return {
                    "healthy": False,
                    "message": f"Ollama running but model '{self.config.model}' not found. "
                               f"Available: {', '.join(model_names[:5])}",
                    "models": model_names,
                }
        except ConnectionError:
            return {
                "healthy": False,
                "message": "Cannot connect to Ollama. Is it running? Try: ollama serve",
            }
        except Exception as e:
            return {
                "healthy": False,
                "message": f"Ollama health check failed: {e}",
            }
    
    async def generate(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        """Generate response using Ollama asynchronously."""
        client = self._get_async_client()
        
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        logger.debug(f"Sending request to Ollama model: {self.config.model}")
        
        try:
            response = await client.chat(
                model=self.config.model,
                messages=messages,
                options={
                    "temperature": self.config.temperature,
                    "num_predict": self.config.max_tokens,
                },
            )
            return response["message"]["content"]
        except Exception as e:
            logger.error(f"Ollama generation error: {e}")
            raise
    
    @retry_with_backoff(config=OLLAMA_RETRY_CONFIG)
    def generate_sync(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        """Generate response using Ollama synchronously with retry."""
        client = self._get_client()
        
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        logger.debug(f"Sending request to Ollama model: {self.config.model}")
        
        try:
            response = client.chat(
                model=self.config.model,
                messages=messages,
                options={
                    "temperature": self.config.temperature,
                    "num_predict": self.config.max_tokens,
                },
            )
            return response["message"]["content"]
        except Exception as e:
            logger.error(f"Ollama generation error: {e}")
            raise
    
    @property
    def provider_name(self) -> str:
        return "Ollama"

