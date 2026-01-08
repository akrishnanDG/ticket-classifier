"""Anthropic (Claude) LLM Provider implementation."""

import os
from typing import Optional

from loguru import logger

from .base import LLMProvider, LLMConfig


class ClaudeProvider(LLMProvider):
    """Anthropic provider for Claude models."""
    
    DEFAULT_MODEL = "claude-sonnet-4-20250514"
    
    def __init__(self, config: Optional[LLMConfig] = None):
        if config is None:
            config = LLMConfig(
                model=self.DEFAULT_MODEL,
                api_key=os.getenv("ANTHROPIC_API_KEY"),
            )
        super().__init__(config)
        self._client = None
        self._async_client = None
    
    def _validate_config(self) -> None:
        """Validate Claude-specific configuration."""
        if not self.config.api_key:
            self.config.api_key = os.getenv("ANTHROPIC_API_KEY")
        if not self.config.api_key:
            raise ValueError(
                "Anthropic API key is required. Set ANTHROPIC_API_KEY environment variable "
                "or pass api_key in config."
            )
        if not self.config.model:
            self.config.model = self.DEFAULT_MODEL
    
    def _get_client(self):
        """Lazy initialization of Anthropic client."""
        if self._client is None:
            try:
                import anthropic
                self._client = anthropic.Anthropic(
                    api_key=self.config.api_key,
                    timeout=self.config.timeout,
                )
            except ImportError:
                raise ImportError("Please install anthropic: pip install anthropic")
        return self._client
    
    def _get_async_client(self):
        """Get async Anthropic client."""
        if self._async_client is None:
            try:
                import anthropic
                self._async_client = anthropic.AsyncAnthropic(
                    api_key=self.config.api_key,
                    timeout=self.config.timeout,
                )
            except ImportError:
                raise ImportError("Please install anthropic: pip install anthropic")
        return self._async_client
    
    async def generate(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        """Generate response using Claude asynchronously."""
        client = self._get_async_client()
        
        logger.debug(f"Sending request to Claude model: {self.config.model}")
        
        try:
            kwargs = {
                "model": self.config.model,
                "max_tokens": self.config.max_tokens,
                "messages": [{"role": "user", "content": prompt}],
            }
            
            if system_prompt:
                kwargs["system"] = system_prompt
            
            # Add temperature if not default
            if self.config.temperature != 1.0:
                kwargs["temperature"] = self.config.temperature
            
            response = await client.messages.create(**kwargs)
            return response.content[0].text
        except Exception as e:
            logger.error(f"Claude generation error: {e}")
            raise
    
    def generate_sync(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        """Generate response using Claude synchronously."""
        client = self._get_client()
        
        logger.debug(f"Sending request to Claude model: {self.config.model}")
        
        try:
            kwargs = {
                "model": self.config.model,
                "max_tokens": self.config.max_tokens,
                "messages": [{"role": "user", "content": prompt}],
            }
            
            if system_prompt:
                kwargs["system"] = system_prompt
            
            # Add temperature if not default
            if self.config.temperature != 1.0:
                kwargs["temperature"] = self.config.temperature
            
            response = client.messages.create(**kwargs)
            return response.content[0].text
        except Exception as e:
            logger.error(f"Claude generation error: {e}")
            raise
    
    @property
    def provider_name(self) -> str:
        return "Claude"

