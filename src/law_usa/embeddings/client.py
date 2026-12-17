from __future__ import annotations

import asyncio
import logging
import math
import time
from collections import OrderedDict
from collections.abc import Sequence
from typing import Any

import httpx
from pydantic import BaseModel

from law_usa.embeddings.config_store import EmbeddingProviderConfig

logger = logging.getLogger(__name__)

_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


class ExternalEmbeddingError(RuntimeError):
    """Raised when an external embedding API call fails or returns invalid vectors."""


class EmbeddingConnectionTestResult(BaseModel):
    """Result of testing connectivity and auto-detecting vector dimensions."""

    ok: bool
    endpoint_url: str
    model_name: str
    detected_dimensions: int | None = None
    latency_ms: float
    error: str | None = None


def _parse_embeddings_response(payload: Any, expected_count: int) -> list[list[float]]:
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        raise ExternalEmbeddingError(
            "Embedding API response missing 'data' array (expected OpenAI-compatible format)"
        )
    data_items = payload["data"]
    if len(data_items) != expected_count:
        raise ExternalEmbeddingError(
            f"Embedding API returned {len(data_items)} vectors for {expected_count} inputs"
        )

    # Sort by index if present, preserving original order otherwise
    indexed: list[tuple[int, list[float]]] = []
    for pos, item in enumerate(data_items):
        if not isinstance(item, dict) or not isinstance(item.get("embedding"), list):
            raise ExternalEmbeddingError(
                f"Embedding API item at position {pos} missing numeric 'embedding' list"
            )
        idx = int(item.get("index", pos))
        raw_vec = item["embedding"]
        if not raw_vec:
            raise ExternalEmbeddingError(f"Embedding vector at index {idx} is empty")
        vec: list[float] = []
        for val in raw_vec:
            fval = float(val)
            if not math.isfinite(fval):
                raise ExternalEmbeddingError(
                    f"Embedding vector at index {idx} contains non-finite value"
                )
            vec.append(fval)
        indexed.append((idx, vec))

    indexed.sort(key=lambda pair: pair[0])
    vectors = [vec for _, vec in indexed]

    dim = len(vectors[0])
    for i, vec in enumerate(vectors[1:], start=1):
        if len(vec) != dim:
            raise ExternalEmbeddingError(
                f"Inconsistent vector dimensions in batch: item 0 has {dim}, item {i} has {len(vec)}"
            )
    return vectors


def _retry_delay_seconds(attempt: int, response: httpx.Response | None = None) -> float:
    if response is not None:
        retry_after = response.headers.get("Retry-After")
        if retry_after:
            try:
                return min(max(float(retry_after), 0.25), 30.0)
            except ValueError:
                pass
    return min(0.5 * (2**attempt), 10.0)


def _should_retry_without_dimensions(status_code: int, body_text: str) -> bool:
    if status_code not in (400, 422):
        return False
    lower = body_text.lower()
    return "dimension" in lower or "unknown field" in lower or "extra_forbidden" in lower


class ExternalEmbeddingClient:
    """OpenAI-compatible external HTTP embedding client with batching, retries, and query LRU cache."""

    def __init__(
        self,
        config: EmbeddingProviderConfig,
        *,
        max_retries: int = 3,
        query_cache_size: int = 256,
        async_http_client: httpx.AsyncClient | None = None,
        sync_http_client: httpx.Client | None = None,
    ) -> None:
        self._config = config
        self._max_retries = max(0, max_retries)
        self._query_cache_size = max(0, query_cache_size)
        self._query_cache: OrderedDict[tuple[str, int | None, str], list[float]] = OrderedDict()
        self._external_async_client = async_http_client
        self._external_sync_client = sync_http_client

    @property
    def config(self) -> EmbeddingProviderConfig:
        return self._config

    def _build_headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if self._config.api_key.strip():
            headers["Authorization"] = f"Bearer {self._config.api_key.strip()}"
        return headers

    def _build_payload(
        self, batch: Sequence[str], *, include_dimensions: bool = True
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self._config.model_name,
            "input": list(batch),
        }
        if include_dimensions and self._config.dimensions is not None:
            payload["dimensions"] = self._config.dimensions
        return payload

    def _cache_get(self, text: str) -> list[float] | None:
        if self._query_cache_size == 0:
            return None
        key = (self._config.model_name, self._config.dimensions, text)
        vec = self._query_cache.get(key)
        if vec is not None:
            self._query_cache.move_to_end(key)
        return vec

    def _cache_put(self, text: str, vec: list[float]) -> None:
        if self._query_cache_size == 0:
            return
        key = (self._config.model_name, self._config.dimensions, text)
        self._query_cache[key] = vec
        self._query_cache.move_to_end(key)
        while len(self._query_cache) > self._query_cache_size:
            self._query_cache.popitem(last=False)

    async def _post_batch_async(
        self, client: httpx.AsyncClient, batch: Sequence[str]
    ) -> list[list[float]]:
        endpoint = self._config.endpoint_url
        headers = self._build_headers()
        include_dimensions = self._config.dimensions is not None
        last_exc: Exception | None = None

        for attempt in range(self._max_retries + 1):
            payload = self._build_payload(batch, include_dimensions=include_dimensions)
            try:
                resp = await client.post(endpoint, headers=headers, json=payload)
            except httpx.HTTPError as exc:
                last_exc = exc
                if attempt < self._max_retries:
                    await asyncio.sleep(_retry_delay_seconds(attempt))
                    continue
                raise ExternalEmbeddingError(
                    f"Embedding HTTP transport error calling {endpoint}: {exc}"
                ) from exc

            if resp.status_code == 200:
                try:
                    data = resp.json()
                except Exception as exc:
                    raise ExternalEmbeddingError(
                        f"Embedding API returned non-JSON response from {endpoint}"
                    ) from exc
                return _parse_embeddings_response(data, expected_count=len(batch))

            body_excerpt = resp.text[:400].strip()
            if include_dimensions and _should_retry_without_dimensions(
                resp.status_code, body_excerpt
            ):
                logger.info(
                    "Provider %s rejected 'dimensions' parameter; retrying without it",
                    endpoint,
                )
                include_dimensions = False
                continue

            if resp.status_code in _RETRYABLE_STATUS_CODES and attempt < self._max_retries:
                await asyncio.sleep(_retry_delay_seconds(attempt, resp))
                continue

            raise ExternalEmbeddingError(
                f"Embedding API HTTP {resp.status_code} from {endpoint}: {body_excerpt}"
            )

        raise ExternalEmbeddingError(
            f"Embedding API failed after retries for {endpoint}: {last_exc}"
        )

    def _post_batch_sync(
        self, client: httpx.Client, batch: Sequence[str]
    ) -> list[list[float]]:
        endpoint = self._config.endpoint_url
        headers = self._build_headers()
        include_dimensions = self._config.dimensions is not None
        last_exc: Exception | None = None

        for attempt in range(self._max_retries + 1):
            payload = self._build_payload(batch, include_dimensions=include_dimensions)
            try:
                resp = client.post(endpoint, headers=headers, json=payload)
            except httpx.HTTPError as exc:
                last_exc = exc
                if attempt < self._max_retries:
                    time.sleep(_retry_delay_seconds(attempt))
                    continue
                raise ExternalEmbeddingError(
                    f"Embedding HTTP transport error calling {endpoint}: {exc}"
                ) from exc

            if resp.status_code == 200:
                try:
                    data = resp.json()
                except Exception as exc:
                    raise ExternalEmbeddingError(
                        f"Embedding API returned non-JSON response from {endpoint}"
                    ) from exc
                return _parse_embeddings_response(data, expected_count=len(batch))

            body_excerpt = resp.text[:400].strip()
            if include_dimensions and _should_retry_without_dimensions(
                resp.status_code, body_excerpt
            ):
                include_dimensions = False
                continue

            if resp.status_code in _RETRYABLE_STATUS_CODES and attempt < self._max_retries:
                time.sleep(_retry_delay_seconds(attempt, resp))
                continue

            raise ExternalEmbeddingError(
                f"Embedding API HTTP {resp.status_code} from {endpoint}: {body_excerpt}"
            )

        raise ExternalEmbeddingError(
            f"Embedding API failed after retries for {endpoint}: {last_exc}"
        )

    async def aembed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if not self._config.is_configured:
            raise ExternalEmbeddingError(
                "Embedding provider is not configured. Configure API Base URL, API Key, and Model Name via /settings or `law-usa embedding configure`."
            )
        if not texts:
            return []

        batch_size = self._config.batch_size
        results: list[list[float]] = []

        if self._external_async_client is not None:
            for i in range(0, len(texts), batch_size):
                batch = texts[i : i + batch_size]
                results.extend(
                    await self._post_batch_async(self._external_async_client, batch)
                )
            return results

        async with httpx.AsyncClient(timeout=self._config.timeout_seconds) as client:
            for i in range(0, len(texts), batch_size):
                batch = texts[i : i + batch_size]
                results.extend(await self._post_batch_async(client, batch))
        return results

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if not self._config.is_configured:
            raise ExternalEmbeddingError(
                "Embedding provider is not configured. Configure API Base URL, API Key, and Model Name via /settings or `law-usa embedding configure`."
            )
        if not texts:
            return []

        batch_size = self._config.batch_size
        results: list[list[float]] = []

        if self._external_sync_client is not None:
            for i in range(0, len(texts), batch_size):
                batch = texts[i : i + batch_size]
                results.extend(
                    self._post_batch_sync(self._external_sync_client, batch)
                )
            return results

        with httpx.Client(timeout=self._config.timeout_seconds) as client:
            for i in range(0, len(texts), batch_size):
                batch = texts[i : i + batch_size]
                results.extend(self._post_batch_sync(client, batch))
        return results

    async def aembed_query(self, text: str) -> list[float]:
        cleaned = " ".join(text.split())
        cached = self._cache_get(cleaned)
        if cached is not None:
            return cached
        vecs = await self.aembed_texts([cleaned])
        self._cache_put(cleaned, vecs[0])
        return vecs[0]

    def embed_query(self, text: str) -> list[float]:
        cleaned = " ".join(text.split())
        cached = self._cache_get(cleaned)
        if cached is not None:
            return cached
        vecs = self.embed_texts([cleaned])
        self._cache_put(cleaned, vecs[0])
        return vecs[0]

    async def atest_connection(self) -> EmbeddingConnectionTestResult:
        t0 = time.perf_counter()
        endpoint = ""
        try:
            endpoint = self._config.endpoint_url
            vecs = await self.aembed_texts(
                ["United States statutory and case law semantic retrieval connectivity probe."]
            )
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return EmbeddingConnectionTestResult(
                ok=True,
                endpoint_url=endpoint,
                model_name=self._config.model_name,
                detected_dimensions=len(vecs[0]),
                latency_ms=elapsed_ms,
            )
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return EmbeddingConnectionTestResult(
                ok=False,
                endpoint_url=endpoint or self._config.api_base_url,
                model_name=self._config.model_name,
                detected_dimensions=None,
                latency_ms=elapsed_ms,
                error=str(exc),
            )

    def test_connection(self) -> EmbeddingConnectionTestResult:
        t0 = time.perf_counter()
        endpoint = ""
        try:
            endpoint = self._config.endpoint_url
            vecs = self.embed_texts(
                ["United States statutory and case law semantic retrieval connectivity probe."]
            )
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return EmbeddingConnectionTestResult(
                ok=True,
                endpoint_url=endpoint,
                model_name=self._config.model_name,
                detected_dimensions=len(vecs[0]),
                latency_ms=elapsed_ms,
            )
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return EmbeddingConnectionTestResult(
                ok=False,
                endpoint_url=endpoint or self._config.api_base_url,
                model_name=self._config.model_name,
                detected_dimensions=None,
                latency_ms=elapsed_ms,
                error=str(exc),
            )
