"""Tests for the retry utilities."""

import pytest
import time
from unittest.mock import Mock, patch

from src.utils.retry import (
    RetryConfig,
    calculate_delay,
    retry_with_backoff,
    LLM_RETRY_CONFIG,
)


class TestRetryConfig:
    """Tests for RetryConfig."""
    
    def test_default_config(self):
        """Test default configuration values."""
        config = RetryConfig()
        assert config.max_retries == 3
        assert config.base_delay == 1.0
        assert config.max_delay == 30.0
        assert config.jitter is True
    
    def test_custom_config(self):
        """Test custom configuration."""
        config = RetryConfig(
            max_retries=5,
            base_delay=0.5,
            max_delay=10.0,
            jitter=False,
        )
        assert config.max_retries == 5
        assert config.base_delay == 0.5
        assert config.max_delay == 10.0
        assert config.jitter is False


class TestCalculateDelay:
    """Tests for calculate_delay function."""
    
    def test_exponential_backoff_no_jitter(self):
        """Test delay calculation without jitter."""
        config = RetryConfig(
            base_delay=1.0,
            exponential_base=2.0,
            max_delay=100.0,
            jitter=False,
        )
        
        assert calculate_delay(0, config) == 1.0
        assert calculate_delay(1, config) == 2.0
        assert calculate_delay(2, config) == 4.0
        assert calculate_delay(3, config) == 8.0
    
    def test_max_delay_cap(self):
        """Test that delay is capped at max_delay."""
        config = RetryConfig(
            base_delay=1.0,
            exponential_base=2.0,
            max_delay=5.0,
            jitter=False,
        )
        
        # 2^10 = 1024, but should be capped at 5
        assert calculate_delay(10, config) == 5.0
    
    def test_jitter_adds_variation(self):
        """Test that jitter adds variation to delays."""
        config = RetryConfig(
            base_delay=1.0,
            exponential_base=2.0,
            max_delay=100.0,
            jitter=True,
        )
        
        # Run multiple times and check for variation
        delays = [calculate_delay(1, config) for _ in range(10)]
        
        # Base delay is 2.0, jitter adds up to 25%
        assert all(2.0 <= d <= 2.5 for d in delays)
        # Should have some variation (not all identical)
        assert len(set(delays)) > 1


class TestRetryWithBackoff:
    """Tests for retry_with_backoff decorator."""
    
    def test_successful_call_no_retry(self):
        """Test that successful calls don't retry."""
        call_count = 0
        
        @retry_with_backoff(config=RetryConfig(max_retries=3))
        def successful_func():
            nonlocal call_count
            call_count += 1
            return "success"
        
        result = successful_func()
        assert result == "success"
        assert call_count == 1
    
    def test_retry_on_failure(self):
        """Test that failures trigger retries."""
        call_count = 0
        config = RetryConfig(
            max_retries=3,
            base_delay=0.01,  # Fast for testing
            jitter=False,
        )
        
        @retry_with_backoff(config=config)
        def failing_func():
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise ConnectionError("Test error")
            return "success"
        
        result = failing_func()
        assert result == "success"
        assert call_count == 3
    
    def test_max_retries_exceeded(self):
        """Test that exception is raised after max retries."""
        call_count = 0
        config = RetryConfig(
            max_retries=2,
            base_delay=0.01,
            jitter=False,
        )
        
        @retry_with_backoff(config=config)
        def always_failing():
            nonlocal call_count
            call_count += 1
            raise ConnectionError("Persistent error")
        
        with pytest.raises(ConnectionError):
            always_failing()
        
        # Should be called max_retries + 1 times
        assert call_count == 3
    
    def test_non_retryable_exception(self):
        """Test that non-retryable exceptions are raised immediately."""
        call_count = 0
        config = RetryConfig(
            max_retries=3,
            retryable_exceptions=(ConnectionError,),
        )
        
        @retry_with_backoff(config=config)
        def raises_value_error():
            nonlocal call_count
            call_count += 1
            raise ValueError("Not retryable")
        
        with pytest.raises(ValueError):
            raises_value_error()
        
        # Should only be called once (no retries)
        assert call_count == 1
    
    def test_on_retry_callback(self):
        """Test that on_retry callback is called."""
        retry_attempts = []
        config = RetryConfig(
            max_retries=2,
            base_delay=0.01,
            jitter=False,
        )
        
        def on_retry(exc, attempt):
            retry_attempts.append((str(exc), attempt))
        
        @retry_with_backoff(config=config, on_retry=on_retry)
        def failing_func():
            if len(retry_attempts) < 2:
                raise ConnectionError("Test error")
            return "success"
        
        result = failing_func()
        assert result == "success"
        assert len(retry_attempts) == 2
        assert all("Test error" in exc for exc, _ in retry_attempts)


class TestLLMRetryConfig:
    """Tests for the default LLM retry config."""
    
    def test_llm_config_exists(self):
        """Test that LLM_RETRY_CONFIG has reasonable defaults."""
        assert LLM_RETRY_CONFIG.max_retries >= 2
        assert LLM_RETRY_CONFIG.base_delay >= 1.0
        assert ConnectionError in LLM_RETRY_CONFIG.retryable_exceptions
        assert TimeoutError in LLM_RETRY_CONFIG.retryable_exceptions

