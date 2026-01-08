"""Factory for creating LLM providers."""

import os
from enum import Enum
from typing import Optional

from .base import LLMProvider, LLMConfig
from .ollama_provider import OllamaProvider
from .openai_provider import OpenAIProvider
from .claude_provider import ClaudeProvider


class ProviderType(str, Enum):
    """Supported LLM provider types."""
    
    OLLAMA = "ollama"
    OPENAI = "openai"
    CLAUDE = "claude"


def create_provider(
    provider_type: ProviderType = ProviderType.OLLAMA,
    config: Optional[LLMConfig] = None,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
) -> LLMProvider:
    """
    Factory function to create LLM providers.
    
    Loads defaults from config.yaml, then applies overrides.
    
    Args:
        provider_type: The type of provider to create (default: Ollama)
        config: Optional complete configuration for the provider
        model: Optional model override
        api_key: Optional API key override
        
    Returns:
        An instance of the requested LLM provider
        
    Raises:
        ValueError: If an unknown provider type is requested
    """
    providers = {
        ProviderType.OLLAMA: OllamaProvider,
        ProviderType.OPENAI: OpenAIProvider,
        ProviderType.CLAUDE: ClaudeProvider,
    }
    
    if provider_type not in providers:
        raise ValueError(
            f"Unknown provider type: {provider_type}. "
            f"Supported types: {list(providers.keys())}"
        )
    
    # If no config provided, build one from config.yaml + overrides
    if config is None:
        config = _build_config_from_yaml(provider_type, model, api_key)
    
    return providers[provider_type](config)


def _build_config_from_yaml(
    provider_type: ProviderType,
    model_override: Optional[str] = None,
    api_key_override: Optional[str] = None,
) -> LLMConfig:
    """Build LLMConfig from config.yaml with optional overrides."""
    from src.config import get_config
    
    app_config = get_config()
    provider_config = app_config.provider
    
    # Get provider-specific settings
    if provider_type == ProviderType.OLLAMA:
        base_url = provider_config.ollama_base_url
        default_model = provider_config.ollama_model
        timeout = provider_config.ollama_timeout
        api_key = api_key_override or os.getenv("OLLAMA_API_KEY")  # For remote/hosted Ollama
    elif provider_type == ProviderType.OPENAI:
        base_url = None
        default_model = provider_config.openai_model
        timeout = 120
        api_key = api_key_override or os.getenv("OPENAI_API_KEY")
    elif provider_type == ProviderType.CLAUDE:
        base_url = None
        default_model = provider_config.claude_model
        timeout = 120
        api_key = api_key_override or os.getenv("ANTHROPIC_API_KEY")
    else:
        base_url = None
        default_model = "unknown"
        timeout = 120
        api_key = api_key_override
    
    return LLMConfig(
        model=model_override or default_model,
        base_url=base_url,
        api_key=api_key,
        timeout=timeout,
        temperature=app_config.classification.temperature,
    )

