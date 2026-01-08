"""OpenAI (ChatGPT) LLM Provider implementation."""

import os
from typing import Optional

from loguru import logger

from .base import LLMProvider, LLMConfig


class OpenAIProvider(LLMProvider):
    """OpenAI provider for ChatGPT models."""
    
    DEFAULT_MODEL = "gpt-4o-mini"
    
    def __init__(self, config: Optional[LLMConfig] = None):
        if config is None:
            config = LLMConfig(
                model=self.DEFAULT_MODEL,
                api_key=os.getenv("OPENAI_API_KEY"),
            )
        super().__init__(config)
        self._client = None
        self._async_client = None
    
    def _validate_config(self) -> None:
        """Validate OpenAI-specific configuration."""
        if not self.config.api_key:
            self.config.api_key = os.getenv("OPENAI_API_KEY")
        if not self.config.api_key:
            raise ValueError(
                "OpenAI API key is required. Set OPENAI_API_KEY environment variable "
                "or pass api_key in config."
            )
        if not self.config.model:
            self.config.model = self.DEFAULT_MODEL
    
    def _get_client(self):
        """Lazy initialization of OpenAI client."""
        if self._client is None:
            try:
                from openai import OpenAI
                self._client = OpenAI(
                    api_key=self.config.api_key,
                    base_url=self.config.base_url,
                    timeout=self.config.timeout,
                )
            except ImportError:
                raise ImportError("Please install openai: pip install openai")
        return self._client
    
    def _get_async_client(self):
        """Get async OpenAI client."""
        if self._async_client is None:
            try:
                from openai import AsyncOpenAI
                self._async_client = AsyncOpenAI(
                    api_key=self.config.api_key,
                    base_url=self.config.base_url,
                    timeout=self.config.timeout,
                )
            except ImportError:
                raise ImportError("Please install openai: pip install openai")
        return self._async_client
    
    async def generate(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        """Generate response using OpenAI asynchronously."""
        client = self._get_async_client()
        
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        logger.debug(f"Sending request to OpenAI model: {self.config.model}")
        
        try:
            response = await client.chat.completions.create(
                model=self.config.model,
                messages=messages,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
            )
            return response.choices[0].message.content
        except Exception as e:
            logger.error(f"OpenAI generation error: {e}")
            raise
    
    def generate_sync(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        """Generate response using OpenAI synchronously."""
        client = self._get_client()
        
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        logger.debug(f"Sending request to OpenAI model: {self.config.model}")
        
        try:
            response = client.chat.completions.create(
                model=self.config.model,
                messages=messages,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
            )
            return response.choices[0].message.content
        except Exception as e:
            logger.error(f"OpenAI generation error: {e}")
            raise
    
    @property
    def provider_name(self) -> str:
        return "OpenAI"

