from __future__ import annotations

import asyncio
import email.utils
import logging
import random
import re
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlparse

import httpx

from law_usa.agents.rate_limiter import DomainRateLimiter

logger = logging.getLogger(__name__)

_RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})
DEFAULT_USER_AGENT = "law-in-usa/0.1 (+https://github.com/law-in-usa; public-legal-research)"
_SENSITIVE_QUERY_RE = re.compile(
    r"([?&](?:api_key|apikey|token|access_token|key|secret)=)([^&\s]+)",
    re.IGNORECASE,
)


def _redact_url_for_log(url: str) -> str:
    """Redact any sensitive query parameter values before logging."""
    return _SENSITIVE_QUERY_RE.sub(r"\1***", url)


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

    async def _request(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
        json: Any = None,
        data: Any = None,
        max_bytes: int | None = None,
        timeout: float | None = None,
        raise_for_status: bool = True,
    ) -> httpx.Response:
        """Execute an HTTP request with domain rate-limiting and exponential backoff retries."""
        domain = urlparse(url).netloc or "default"
        safe_url = _redact_url_for_log(url)
        last_exc: Exception | None = None

        req_kwargs: dict[str, Any] = {}
        if headers is not None:
            req_kwargs["headers"] = headers
        if params is not None:
            req_kwargs["params"] = params
        if json is not None:
            req_kwargs["json"] = json
        if data is not None:
            req_kwargs["data"] = data
        if timeout is not None:
            req_kwargs["timeout"] = timeout

        for attempt in range(self._max_retries + 1):
            try:
                async with self._rate_limiter.limit(domain):
                    if max_bytes is not None:
                        stream_kwargs: dict[str, Any] = {}
                        if headers is not None:
                            stream_kwargs["headers"] = headers
                        if params is not None:
                            stream_kwargs["params"] = params
                        if timeout is not None:
                            stream_kwargs["timeout"] = timeout
                        async with self._client.stream(
                            method, url, **stream_kwargs
                        ) as streamed:
                            content_length = streamed.headers.get("Content-Length")
                            if content_length and content_length.isdigit():
                                if int(content_length) > max_bytes:
                                    raise HttpSizeLimitError(
                                        f"Response Content-Length {content_length} exceeds {max_bytes} bytes for {safe_url}"
                                    )
                            chunks: list[bytes] = []
                            total = 0
                            async for chunk in streamed.aiter_bytes():
                                total += len(chunk)
                                if total > max_bytes:
                                    raise HttpSizeLimitError(
                                        f"Response stream exceeded {max_bytes} bytes for {safe_url}"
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
                        response = await self._client.request(method, url, **req_kwargs)
            except HttpSizeLimitError:
                raise
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = exc
                if attempt >= self._max_retries:
                    raise HttpClientError(
                        f"HTTP transport failure after {attempt + 1} attempts for {safe_url}: {exc}"
                    ) from exc
                delay = 0.5 * (2**attempt) + random.uniform(0.0, 0.25)
                logger.warning(
                    "HTTP %s transport error for %s (attempt %d/%d): %s; sleeping %.2fs",
                    method,
                    safe_url,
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
                    "Retryable HTTP %d for %s %s (attempt %d/%d); sleeping %.2fs",
                    response.status_code,
                    method,
                    safe_url,
                    attempt + 1,
                    self._max_retries + 1,
                    delay,
                )
                await asyncio.sleep(delay)
                continue

            if raise_for_status:
                response.raise_for_status()
            return response

        raise HttpClientError(f"Exhausted retries for {safe_url}: {last_exc}")

    async def get(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
        max_bytes: int | None = None,
        timeout: float | None = None,
        raise_for_status: bool = True,
    ) -> httpx.Response:
        """Fetch a URL with domain rate-limiting and exponential backoff retries."""
        return await self._request(
            "GET",
            url,
            headers=headers,
            params=params,
            max_bytes=max_bytes,
            timeout=timeout,
            raise_for_status=raise_for_status,
        )

    async def get_json(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> Any:
        response = await self.get(url, headers=headers, params=params, timeout=timeout)
        return response.json()

    async def get_bytes(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        max_bytes: int | None = None,
        timeout: float | None = None,
    ) -> bytes:
        response = await self.get(
            url, headers=headers, max_bytes=max_bytes, timeout=timeout
        )
        return response.content

    async def post(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
        json: Any = None,
        data: Any = None,
        timeout: float | None = None,
        raise_for_status: bool = True,
    ) -> httpx.Response:
        """POST to a URL with domain rate-limiting and exponential backoff retries."""
        return await self._request(
            "POST",
            url,
            headers=headers,
            params=params,
            json=json,
            data=data,
            timeout=timeout,
            raise_for_status=raise_for_status,
        )

    async def post_json(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
        json: Any = None,
        data: Any = None,
        timeout: float | None = None,
    ) -> Any:
        response = await self.post(
            url,
            headers=headers,
            params=params,
            json=json,
            data=data,
            timeout=timeout,
        )
        return response.json()
