"""
Retry utilities with exponential backoff for production reliability.
"""

import time
import random
from functools import wraps
from typing import Callable, Type, Tuple, Optional
from loguru import logger


class RetryConfig:
    """Configuration for retry behavior."""
    
    def __init__(
        self,
        max_retries: int = 3,
        base_delay: float = 1.0,
        max_delay: float = 30.0,
        exponential_base: float = 2.0,
        jitter: bool = True,
        retryable_exceptions: Tuple[Type[Exception], ...] = (Exception,),
    ):
        """
        Initialize retry configuration.
        
        Args:
            max_retries: Maximum number of retry attempts
            base_delay: Initial delay between retries (seconds)
            max_delay: Maximum delay between retries (seconds)
            exponential_base: Base for exponential backoff
            jitter: Add random jitter to prevent thundering herd
            retryable_exceptions: Tuple of exception types to retry on
        """
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.max_delay = max_delay
        self.exponential_base = exponential_base
        self.jitter = jitter
        self.retryable_exceptions = retryable_exceptions


# Default configuration for LLM calls
LLM_RETRY_CONFIG = RetryConfig(
    max_retries=3,
    base_delay=2.0,
    max_delay=30.0,
    exponential_base=2.0,
    jitter=True,
    retryable_exceptions=(
        ConnectionError,
        TimeoutError,
        OSError,
    ),
)


def calculate_delay(attempt: int, config: RetryConfig) -> float:
    """
    Calculate delay for a given retry attempt with exponential backoff.
    
    Args:
        attempt: Current attempt number (0-indexed)
        config: Retry configuration
        
    Returns:
        Delay in seconds
    """
    delay = config.base_delay * (config.exponential_base ** attempt)
    delay = min(delay, config.max_delay)
    
    if config.jitter:
        # Add up to 25% random jitter
        jitter_amount = delay * 0.25 * random.random()
        delay += jitter_amount
    
    return delay


def retry_with_backoff(
    config: Optional[RetryConfig] = None,
    on_retry: Optional[Callable[[Exception, int], None]] = None,
):
    """
    Decorator that retries a function with exponential backoff.
    
    Args:
        config: Retry configuration (uses LLM_RETRY_CONFIG if None)
        on_retry: Optional callback called on each retry with (exception, attempt)
        
    Returns:
        Decorated function
    """
    if config is None:
        config = LLM_RETRY_CONFIG
    
    def decorator(func: Callable):
        @wraps(func)
        def wrapper(*args, **kwargs):
            last_exception = None
            
            for attempt in range(config.max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except config.retryable_exceptions as e:
                    last_exception = e
                    
                    if attempt < config.max_retries:
                        delay = calculate_delay(attempt, config)
                        logger.warning(
                            f"Attempt {attempt + 1}/{config.max_retries + 1} failed: {e}. "
                            f"Retrying in {delay:.1f}s..."
                        )
                        
                        if on_retry:
                            on_retry(e, attempt)
                        
                        time.sleep(delay)
                    else:
                        logger.error(
                            f"All {config.max_retries + 1} attempts failed. "
                            f"Last error: {e}"
                        )
                except Exception as e:
                    # Non-retryable exception, raise immediately
                    raise
            
            # All retries exhausted
            raise last_exception
        
        return wrapper
    return decorator


async def retry_with_backoff_async(
    func: Callable,
    config: Optional[RetryConfig] = None,
    *args,
    **kwargs,
):
    """
    Async version of retry with backoff.
    
    Args:
        func: Async function to call
        config: Retry configuration
        *args, **kwargs: Arguments to pass to func
        
    Returns:
        Result of func
    """
    import asyncio
    
    if config is None:
        config = LLM_RETRY_CONFIG
    
    last_exception = None
    
    for attempt in range(config.max_retries + 1):
        try:
            return await func(*args, **kwargs)
        except config.retryable_exceptions as e:
            last_exception = e
            
            if attempt < config.max_retries:
                delay = calculate_delay(attempt, config)
                logger.warning(
                    f"Attempt {attempt + 1}/{config.max_retries + 1} failed: {e}. "
                    f"Retrying in {delay:.1f}s..."
                )
                await asyncio.sleep(delay)
            else:
                logger.error(
                    f"All {config.max_retries + 1} attempts failed. "
                    f"Last error: {e}"
                )
        except Exception:
            raise
    
    raise last_exception

