"""Async rate limiting and exponential backoff helpers."""

import asyncio
import random
import time
from collections.abc import Awaitable, Callable
from typing import TypeVar

from app.llm.exceptions import ProviderTransientError

T = TypeVar("T")


class AsyncRateLimiter:
    """Enforces a minimum interval between outgoing provider requests."""

    def __init__(
        self,
        requests_per_minute: int = 30,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._min_interval = 60.0 / max(1, requests_per_minute) if requests_per_minute > 0 else 0.0
        self._sleep_fn = sleep_fn
        self._lock = asyncio.Lock()
        self._next_allowed_at = 0.0

    async def acquire(self) -> None:
        """Wait until the next request slot is available."""
        if self._min_interval <= 0:
            return
        async with self._lock:
            now = time.monotonic()
            wait_seconds = self._next_allowed_at - now
            if wait_seconds > 0:
                await self._sleep_fn(wait_seconds)
                now = time.monotonic()
            self._next_allowed_at = now + self._min_interval


async def retry_with_backoff(
    operation: Callable[[], Awaitable[T]],
    *,
    max_retries: int = 3,
    base_delay: float = 2.0,
    max_delay: float = 60.0,
    jitter_ratio: float = 0.2,
    sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> T:
    """Retry an async call on ProviderTransientError (429 / 5xx / network errors)."""
    attempt = 0
    while True:
        try:
            return await operation()
        except ProviderTransientError as exc:
            if attempt >= max_retries:
                raise
            effective_base = base_delay
            if exc.status_code == 429 and base_delay > 0:
                effective_base = max(base_delay, 6.0)
            delay = min(max_delay, effective_base * (2**attempt))
            if exc.retry_after_seconds is not None and exc.retry_after_seconds > 0:
                delay = max(delay, min(120.0, exc.retry_after_seconds))
            if jitter_ratio > 0 and delay > 0:
                delay += random.uniform(0.0, delay * jitter_ratio)
            if delay > 0:
                await sleep_fn(delay)
            attempt += 1
