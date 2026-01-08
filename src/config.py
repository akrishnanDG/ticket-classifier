"""
Configuration management for Ticket Classification Agent.

Loads configuration from:
1. Default values (hardcoded)
2. config.yaml file (if exists)
3. Environment variables
4. CLI arguments (highest priority)
"""

import os
from pathlib import Path
from typing import Any, Dict, Optional
from dataclasses import dataclass, field

from loguru import logger


@dataclass
class ProviderConfig:
    """Provider-specific configuration."""
    default: str = "ollama"
    
    # Ollama
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"
    ollama_timeout: int = 120
    
    # OpenAI
    openai_model: str = "gpt-4o-mini"
    
    # Claude
    claude_model: str = "claude-sonnet-4-20250514"


@dataclass
class ClassificationConfig:
    """Classification settings."""
    temperature: float = 0.3
    batch_size: int = 50
    refine: bool = True
    compute_metrics: bool = True


@dataclass
class FastModeConfig:
    """Fast mode settings."""
    workers: int = 4
    description_max_length: int = 300
    min_component_groups: int = 3
    max_component_groups: int = 20


@dataclass
class TextProcessingConfig:
    """Text processing settings."""
    max_description_length: int = 500
    remove_code_blocks: bool = True
    remove_urls: bool = True


@dataclass
class QualityConfig:
    """Quality metrics settings."""
    min_themes_ratio: float = 0.1
    max_themes_ratio: float = 0.4
    min_themes: int = 3
    max_themes: int = 20
    excellent_threshold: float = 0.85
    good_threshold: float = 0.70
    fair_threshold: float = 0.50


@dataclass
class GuidedConfig:
    """Guided mode settings."""
    confidence_threshold: float = 0.5
    allow_new_categories: bool = True
    new_category_threshold: int = 3


@dataclass
class RetryConfig:
    """Retry settings."""
    max_retries: int = 3
    base_delay: float = 2.0
    max_delay: float = 30.0
    exponential_base: float = 2.0


@dataclass
class SmartAgentDomainConfig:
    """Domain-specific settings for the smart agent."""
    # Domain stop words (common words in your domain that don't help clustering)
    stop_words: list = field(default_factory=list)
    
    # Generic name patterns to reject (too vague for category names)
    generic_patterns: list = field(default_factory=list)
    
    # Good examples for naming prompt (generic examples)
    good_name_examples: list = field(default_factory=lambda: [
        "Password Reset Failures", "API Rate Limit Errors", 
        "Dashboard Loading Issues", "Data Export Problems"
    ])
    
    # Bad examples for naming prompt (generic examples)
    bad_name_examples: list = field(default_factory=lambda: [
        "General Issues", "Feature Requests", "Bug Reports", "Updates"
    ])


@dataclass 
class SmartAgentConfig:
    """Smart agent settings."""
    # Cluster bounds
    min_clusters: int = 8
    max_clusters: int = 15
    
    # Validation thresholds
    large_cluster_pct: float = 0.20
    similar_cluster_threshold: float = 0.80
    outlier_threshold: float = 0.30
    
    # Text processing
    max_words_per_ticket: int = 50
    max_cluster_name_length: int = 30
    high_freq_word_threshold: float = 0.40
    
    # Learning
    min_tickets_to_learn: int = 3
    sub_clusters_on_split: int = 3
    
    # Domain-specific config
    domain: SmartAgentDomainConfig = field(default_factory=SmartAgentDomainConfig)


@dataclass
class AppConfig:
    """Complete application configuration."""
    provider: ProviderConfig = field(default_factory=ProviderConfig)
    classification: ClassificationConfig = field(default_factory=ClassificationConfig)
    fast_mode: FastModeConfig = field(default_factory=FastModeConfig)
    text_processing: TextProcessingConfig = field(default_factory=TextProcessingConfig)
    quality: QualityConfig = field(default_factory=QualityConfig)
    guided: GuidedConfig = field(default_factory=GuidedConfig)
    retry: RetryConfig = field(default_factory=RetryConfig)
    smart_agent: SmartAgentConfig = field(default_factory=SmartAgentConfig)
    
    @classmethod
    def load(cls, config_path: Optional[str] = None) -> "AppConfig":
        """
        Load configuration from file and environment.
        
        Priority (lowest to highest):
        1. Default values
        2. config.yaml file
        3. Environment variables
        
        Args:
            config_path: Optional path to config file
            
        Returns:
            AppConfig instance
        """
        config = cls()
        
        # Try to load from YAML file
        if config_path:
            yaml_path = Path(config_path)
        else:
            # Look for config.yaml in common locations
            search_paths = [
                Path("config.yaml"),
                Path("config.yml"),
                Path.home() / ".ticket-classify" / "config.yaml",
            ]
            yaml_path = None
            for path in search_paths:
                if path.exists():
                    yaml_path = path
                    break
        
        if yaml_path and yaml_path.exists():
            config = cls._load_from_yaml(yaml_path, config)
            logger.info(f"Loaded config from {yaml_path}")
        
        # Override with environment variables
        config = cls._load_from_env(config)
        
        return config
    
    @classmethod
    def _load_from_yaml(cls, path: Path, config: "AppConfig") -> "AppConfig":
        """Load configuration from YAML file."""
        try:
            import yaml
            
            with open(path, 'r') as f:
                data = yaml.safe_load(f)
            
            if not data:
                return config
            
            # Provider settings
            if "provider" in data:
                p = data["provider"]
                if "default" in p:
                    config.provider.default = p["default"]
                if "ollama" in p:
                    o = p["ollama"]
                    config.provider.ollama_base_url = o.get("base_url", config.provider.ollama_base_url)
                    config.provider.ollama_model = o.get("default_model", config.provider.ollama_model)
                    config.provider.ollama_timeout = o.get("timeout", config.provider.ollama_timeout)
                if "openai" in p:
                    config.provider.openai_model = p["openai"].get("default_model", config.provider.openai_model)
                if "claude" in p:
                    config.provider.claude_model = p["claude"].get("default_model", config.provider.claude_model)
            
            # Classification settings
            if "classification" in data:
                c = data["classification"]
                config.classification.temperature = c.get("temperature", config.classification.temperature)
                config.classification.batch_size = c.get("batch_size", config.classification.batch_size)
                config.classification.refine = c.get("refine", config.classification.refine)
                config.classification.compute_metrics = c.get("compute_metrics", config.classification.compute_metrics)
            
            # Fast mode settings
            if "fast_mode" in data:
                f = data["fast_mode"]
                config.fast_mode.workers = f.get("workers", config.fast_mode.workers)
                config.fast_mode.description_max_length = f.get("description_max_length", config.fast_mode.description_max_length)
            
            # Text processing
            if "text_processing" in data:
                t = data["text_processing"]
                config.text_processing.max_description_length = t.get("max_description_length", config.text_processing.max_description_length)
            
            # Quality settings
            if "quality" in data:
                q = data["quality"]
                config.quality.min_themes_ratio = q.get("min_themes_ratio", config.quality.min_themes_ratio)
                config.quality.max_themes_ratio = q.get("max_themes_ratio", config.quality.max_themes_ratio)
                config.quality.excellent_threshold = q.get("excellent_threshold", config.quality.excellent_threshold)
                config.quality.good_threshold = q.get("good_threshold", config.quality.good_threshold)
            
            # Guided settings
            if "guided" in data:
                g = data["guided"]
                config.guided.confidence_threshold = g.get("confidence_threshold", config.guided.confidence_threshold)
                config.guided.allow_new_categories = g.get("allow_new_categories", config.guided.allow_new_categories)
            
            # Retry settings
            if "retry" in data:
                r = data["retry"]
                config.retry.max_retries = r.get("max_retries", config.retry.max_retries)
                config.retry.base_delay = r.get("base_delay", config.retry.base_delay)
                config.retry.max_delay = r.get("max_delay", config.retry.max_delay)
            
            # Smart agent settings
            if "smart_agent" in data:
                s = data["smart_agent"]
                config.smart_agent.min_clusters = s.get("min_clusters", config.smart_agent.min_clusters)
                config.smart_agent.max_clusters = s.get("max_clusters", config.smart_agent.max_clusters)
                config.smart_agent.large_cluster_pct = s.get("large_cluster_pct", config.smart_agent.large_cluster_pct)
                config.smart_agent.similar_cluster_threshold = s.get("similar_cluster_threshold", config.smart_agent.similar_cluster_threshold)
                config.smart_agent.outlier_threshold = s.get("outlier_threshold", config.smart_agent.outlier_threshold)
                config.smart_agent.max_words_per_ticket = s.get("max_words_per_ticket", config.smart_agent.max_words_per_ticket)
                config.smart_agent.max_cluster_name_length = s.get("max_cluster_name_length", config.smart_agent.max_cluster_name_length)
                
                # Domain-specific settings
                if "domain" in s:
                    d = s["domain"]
                    config.smart_agent.domain.stop_words = d.get("stop_words", config.smart_agent.domain.stop_words)
                    config.smart_agent.domain.generic_patterns = d.get("generic_patterns", config.smart_agent.domain.generic_patterns)
                    config.smart_agent.domain.good_name_examples = d.get("good_name_examples", config.smart_agent.domain.good_name_examples)
                    config.smart_agent.domain.bad_name_examples = d.get("bad_name_examples", config.smart_agent.domain.bad_name_examples)
            
        except ImportError:
            logger.warning("PyYAML not installed, skipping config file")
        except Exception as e:
            logger.warning(f"Failed to load config from {path}: {e}")
        
        return config
    
    @classmethod
    def _load_from_env(cls, config: "AppConfig") -> "AppConfig":
        """Override config with environment variables."""
        # Provider
        if os.getenv("TICKET_CLASSIFY_PROVIDER"):
            config.provider.default = os.getenv("TICKET_CLASSIFY_PROVIDER")
        if os.getenv("OLLAMA_BASE_URL"):
            config.provider.ollama_base_url = os.getenv("OLLAMA_BASE_URL")
        
        # Classification
        if os.getenv("TICKET_CLASSIFY_TEMPERATURE"):
            config.classification.temperature = float(os.getenv("TICKET_CLASSIFY_TEMPERATURE"))
        if os.getenv("TICKET_CLASSIFY_BATCH_SIZE"):
            config.classification.batch_size = int(os.getenv("TICKET_CLASSIFY_BATCH_SIZE"))
        
        return config
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return {
            "provider": {
                "default": self.provider.default,
                "ollama_base_url": self.provider.ollama_base_url,
                "ollama_model": self.provider.ollama_model,
                "ollama_timeout": self.provider.ollama_timeout,
                "openai_model": self.provider.openai_model,
                "claude_model": self.provider.claude_model,
            },
            "classification": {
                "temperature": self.classification.temperature,
                "batch_size": self.classification.batch_size,
                "refine": self.classification.refine,
                "compute_metrics": self.classification.compute_metrics,
            },
            "fast_mode": {
                "workers": self.fast_mode.workers,
                "description_max_length": self.fast_mode.description_max_length,
            },
            "text_processing": {
                "max_description_length": self.text_processing.max_description_length,
            },
            "quality": {
                "min_themes_ratio": self.quality.min_themes_ratio,
                "max_themes_ratio": self.quality.max_themes_ratio,
            },
            "guided": {
                "confidence_threshold": self.guided.confidence_threshold,
                "allow_new_categories": self.guided.allow_new_categories,
            },
            "retry": {
                "max_retries": self.retry.max_retries,
                "base_delay": self.retry.base_delay,
                "max_delay": self.retry.max_delay,
            },
        }


# Global config instance (lazy loaded)
_config: Optional[AppConfig] = None


def get_config(config_path: Optional[str] = None) -> AppConfig:
    """
    Get the application configuration.
    
    Loads config on first call, returns cached instance on subsequent calls.
    
    Args:
        config_path: Optional path to config file
        
    Returns:
        AppConfig instance
    """
    global _config
    if _config is None:
        _config = AppConfig.load(config_path)
    return _config


def reload_config(config_path: Optional[str] = None) -> AppConfig:
    """Force reload of configuration."""
    global _config
    _config = AppConfig.load(config_path)
    return _config

