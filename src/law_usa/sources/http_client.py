from __future__ import annotations

import asyncio
import email.utils
import logging
import random
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlparse

import httpx

from law_usa.agents.rate_limiter import DomainRateLimiter

logger = logging.getLogger(__name__)

_RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})
DEFAULT_USER_AGENT = "law-in-usa/0.1 (+https://github.com/law-in-usa; public-legal-research)"


class HttpClientError(RuntimeError):
    """Raised when an HTTP request fails after retries or exceeds byte limits."""


class HttpSizeLimitError(HttpClientError):
    """Raised when a response exceeds max_bytes."""


def parse_retry_after(header_value: str | None) -> float | None:
    """Parse HTTP Retry-After header (seconds or HTTP-date) into seconds."""
    if not header_value:
        return None
    stripped = header_value.strip()
    if not stripped:
        return None
    try:
        seconds = float(stripped)
        return max(0.0, min(seconds, 30.0))
    except ValueError:
        pass
    try:
        dt = email.utils.parsedate_to_datetime(stripped)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        delta = (dt - datetime.now(UTC)).total_seconds()
        return max(0.0, min(delta, 30.0))
    except (TypeError, ValueError):
        return None


class ResilientHttpClient:
    """Async HTTP client with per-domain rate limiting, gzip support, and retry/backoff."""

    def __init__(
        self,
        *,
        rate_limiter: DomainRateLimiter | None = None,
        timeout_seconds: float = 30.0,
        max_retries: int = 3,
        client: httpx.AsyncClient | None = None,
        user_agent: str = DEFAULT_USER_AGENT,
    ) -> None:
        self._rate_limiter = rate_limiter or DomainRateLimiter()
        self._timeout = timeout_seconds
        self._max_retries = max(0, max_retries)
        self._owns_client = client is None
        self._user_agent = user_agent
        self._client = client or httpx.AsyncClient(
            follow_redirects=True,
            timeout=httpx.Timeout(timeout_seconds),
            headers={
                "User-Agent": user_agent,
                "Accept-Encoding": "gzip, deflate",
            },
        )

    async def __aenter__(self) -> ResilientHttpClient:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def get(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
        max_bytes: int | None = None,
        raise_for_status: bool = True,
    ) -> httpx.Response:
        """Fetch a URL with domain rate-limiting and exponential backoff retries."""
        domain = urlparse(url).netloc or "default"
        last_exc: Exception | None = None

        for attempt in range(self._max_retries + 1):
            try:
                async with self._rate_limiter.limit(domain):
                    if max_bytes is not None:
                        async with self._client.stream(
                            "GET", url, headers=headers, params=params
                        ) as streamed:
                            content_length = streamed.headers.get("Content-Length")
                            if content_length and content_length.isdigit():
                                if int(content_length) > max_bytes:
                                    raise HttpSizeLimitError(
                                        f"Response Content-Length {content_length} exceeds {max_bytes} bytes for {url}"
                                    )
                            chunks: list[bytes] = []
                            total = 0
                            async for chunk in streamed.aiter_bytes():
                                total += len(chunk)
                                if total > max_bytes:
                                    raise HttpSizeLimitError(
                                        f"Response stream exceeded {max_bytes} bytes for {url}"
                                    )
                                chunks.append(chunk)
                            body = b"".join(chunks)
                            clean_headers = httpx.Headers(
                                [
                                    (k, v)
                                    for k, v in streamed.headers.multi_items()
                                    if k.lower()
                                    not in {"content-encoding", "content-length"}
                                ]
                            )
                            response = httpx.Response(
                                status_code=streamed.status_code,
                                headers=clean_headers,
                                content=body,
                                request=streamed.request,
                            )
                    else:
                        response = await self._client.get(
                            url, headers=headers, params=params
                        )
            except HttpSizeLimitError:
                raise
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = exc
                if attempt >= self._max_retries:
                    raise HttpClientError(
                        f"HTTP transport failure after {attempt + 1} attempts for {url}: {exc}"
                    ) from exc
                delay = 0.5 * (2**attempt) + random.uniform(0.0, 0.25)
                logger.warning(
                    "HTTP transport error for %s (attempt %d/%d): %s; sleeping %.2fs",
                    url,
                    attempt + 1,
                    self._max_retries + 1,
                    exc,
                    delay,
                )
                await asyncio.sleep(delay)
                continue

            if response.status_code in _RETRYABLE_STATUS_CODES:
                if attempt >= self._max_retries:
                    if raise_for_status:
                        response.raise_for_status()
                    return response
                retry_after = parse_retry_after(response.headers.get("Retry-After"))
                delay = (
                    retry_after
                    if retry_after is not None
                    else 0.5 * (2**attempt) + random.uniform(0.0, 0.25)
                )
                logger.warning(
                    "Retryable HTTP %d for %s (attempt %d/%d); sleeping %.2fs",
                    response.status_code,
                    url,
                    attempt + 1,
                    self._max_retries + 1,
                    delay,
                )
                await asyncio.sleep(delay)
                continue

            if raise_for_status:
                response.raise_for_status()
            return response

        raise HttpClientError(f"Exhausted retries for {url}: {last_exc}")

    async def get_json(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
    ) -> Any:
        response = await self.get(url, headers=headers, params=params)
        return response.json()

    async def get_bytes(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        max_bytes: int | None = None,
    ) -> bytes:
        response = await self.get(url, headers=headers, max_bytes=max_bytes)
        return response.content
