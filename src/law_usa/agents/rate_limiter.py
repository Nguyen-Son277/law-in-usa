from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass


@dataclass(frozen=True)
class DomainLimitConfig:
    """Rate limit and concurrency configuration for a single domain."""

    rate_per_second: float
    burst_capacity: float
    max_concurrency: int


DEFAULT_DOMAIN_LIMITS: dict[str, DomainLimitConfig] = {
    "www.law.cornell.edu": DomainLimitConfig(2.5, 3.0, 2),
    "www.govinfo.gov": DomainLimitConfig(5.0, 5.0, 4),
    "www.ecfr.gov": DomainLimitConfig(5.0, 5.0, 4),
    "www.federalregister.gov": DomainLimitConfig(5.0, 5.0, 4),
    "www.supremecourt.gov": DomainLimitConfig(3.0, 3.0, 3),
    "public.law": DomainLimitConfig(3.0, 3.0, 3),
    "law.onecle.com": DomainLimitConfig(3.0, 3.0, 3),
    "v3.openstates.org": DomainLimitConfig(2.0, 2.0, 2),
    "oss-data-us.vaquill.ai": DomainLimitConfig(8.0, 8.0, 6),
}

DEFAULT_FALLBACK_LIMIT = DomainLimitConfig(4.0, 4.0, 4)


class _DomainBucket:
    """Per-domain token bucket and concurrency semaphore without sleeping under locks."""

    def __init__(self, config: DomainLimitConfig) -> None:
        self._rate = max(config.rate_per_second, 0.1)
        self._capacity = max(config.burst_capacity, 1.0)
        self._tokens = self._capacity
        self._last_refill = time.monotonic()
        self._lock = asyncio.Lock()
        self.semaphore = asyncio.Semaphore(max(config.max_concurrency, 1))

    async def acquire_token(self) -> None:
        while True:
            async with self._lock:
                now = time.monotonic()
                elapsed = max(0.0, now - self._last_refill)
                if elapsed > 0:
                    self._tokens = min(
                        self._capacity, self._tokens + elapsed * self._rate
                    )
                    self._last_refill = now
                if self._tokens >= 1.0:
                    self._tokens -= 1.0
                    return
                wait_seconds = (1.0 - self._tokens) / self._rate
            await asyncio.sleep(wait_seconds)


class DomainRateLimiter:
    """Async per-domain rate limiter and concurrency guard."""

    def __init__(
        self,
        domain_limits: dict[str, DomainLimitConfig] | None = None,
        fallback_limit: DomainLimitConfig = DEFAULT_FALLBACK_LIMIT,
    ) -> None:
        self._configs = dict(DEFAULT_DOMAIN_LIMITS)
        if domain_limits:
            self._configs.update(domain_limits)
        self._fallback = fallback_limit
        self._buckets: dict[str, _DomainBucket] = {}
        self._registry_lock = asyncio.Lock()

    def _resolve_config(self, domain: str) -> DomainLimitConfig:
        normalized = domain.lower().split(":")[0]
        if normalized in self._configs:
            return self._configs[normalized]
        if normalized.endswith(".public.law"):
            return self._configs.get("public.law", self._fallback)
        return self._fallback

    async def _get_bucket(self, domain: str) -> _DomainBucket:
        normalized = domain.lower().split(":")[0]
        bucket = self._buckets.get(normalized)
        if bucket is not None:
            return bucket
        async with self._registry_lock:
            bucket = self._buckets.get(normalized)
            if bucket is None:
                bucket = _DomainBucket(self._resolve_config(normalized))
                self._buckets[normalized] = bucket
            return bucket

    @asynccontextmanager
    async def limit(self, domain: str) -> AsyncIterator[None]:
        bucket = await self._get_bucket(domain)
        async with bucket.semaphore:
            await bucket.acquire_token()
            yield
