"""Firecrawl instant legal web search fallback.

Searches authoritative U.S. legal sources through the Firecrawl Search API (Cloud or self-hosted),
filters results to an allow-list of trusted legal domains, normalizes them into
``NormalizedLegalDocument`` records, persists them idempotently into PostgreSQL, and returns them as
``EvidenceItem`` objects tagged ``retrieval_mode="firecrawl"``.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
import time
import weakref
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any, Literal
from urllib.parse import urlparse

import httpx
from psycopg_pool import AsyncConnectionPool, ConnectionPool
from pydantic import BaseModel, Field, field_validator

from law_usa.agents.normalizer import ValidationNormalizerAgent, parse_http_or_iso_date
from law_usa.agents.state_registry import STATE_REGISTRY
from law_usa.config import Settings, get_settings
from law_usa.db.repository import AsyncLegalDocumentRepository
from law_usa.embeddings.config_store import mask_api_key
from law_usa.models import (
    DocType,
    NormalizedLegalDocument,
    RawLegalRecord,
    extract_citations,
    normalize_inline_text,
    parse_structured_federal_citation,
)

logger = logging.getLogger(__name__)

FIRECRAWL_CLOUD_BASE_URL = "https://api.firecrawl.dev"
FIRECRAWL_SOURCE_NAME = "firecrawl_search"
FIRECRAWL_RETRIEVAL_MODE = "firecrawl"
QUERY_CACHE_TTL_SECONDS = 600.0
MIN_CONTENT_CHARS = 120
MAX_CONTENT_CHARS = 60_000

# Hostname suffixes accepted by default. "gov" / "us" match any *.gov / *.us host
# (e.g. nysenate.gov, statutes.capitol.texas.gov, legis.state.xx.us).
DEFAULT_AUTHORITATIVE_LEGAL_DOMAINS: tuple[str, ...] = (
    "gov",
    "us",
    "law.cornell.edu",
    "govinfo.gov",
    "ecfr.gov",
    "federalregister.gov",
    "supremecourt.gov",
    "courtlistener.com",
    "uscode.house.gov",
    "law.justia.com",
    "public.law",
    "casetext.com",
)

_FEDERAL_HOSTS: tuple[str, ...] = (
    "uscode.house.gov",
    "govinfo.gov",
    "ecfr.gov",
    "federalregister.gov",
    "supremecourt.gov",
    "congress.gov",
    "regulations.gov",
    "justice.gov",
    "uscourts.gov",
    # Federal agencies whose 2-letter label collides with a state code (va.gov = Veterans Affairs).
    "va.gov",
    # Federal hosts whose name contains a state name ("indianaffairs" -> "indiana").
    "indianaffairs.gov",
)

_GET_CONFIG_SQL = """
SELECT enabled, api_base_url, api_key, allowed_domains, max_results, timeout_seconds, updated_at
FROM firecrawl_config
WHERE id = 1
""".strip()

_UPSERT_CONFIG_SQL = """
INSERT INTO firecrawl_config (
    id, enabled, api_base_url, api_key, allowed_domains, max_results, timeout_seconds, updated_at
) VALUES (
    1, %(enabled)s, %(api_base_url)s, %(api_key)s, %(allowed_domains)s, %(max_results)s,
    %(timeout_seconds)s, now()
)
ON CONFLICT (id) DO UPDATE SET
    enabled = EXCLUDED.enabled,
    api_base_url = EXCLUDED.api_base_url,
    api_key = EXCLUDED.api_key,
    allowed_domains = EXCLUDED.allowed_domains,
    max_results = EXCLUDED.max_results,
    timeout_seconds = EXCLUDED.timeout_seconds,
    updated_at = now()
RETURNING updated_at
""".strip()

_DELETE_CONFIG_SQL = "DELETE FROM firecrawl_config WHERE id = 1"

_LOOKUP_IDS_SQL = """
SELECT id, jurisdiction, doc_type, canonical_id
FROM legal_documents
WHERE (jurisdiction, doc_type, canonical_id) IN (
    SELECT * FROM unnest(%(jurs)s::text[], %(types)s::text[], %(cids)s::text[])
)
""".strip()


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


def normalize_domain_entry(raw: str) -> str:
    """Normalize a domain allow-list entry ('*.gov', '.gov', 'https://x.gov/') to a bare suffix."""
    cleaned = (raw or "").strip().lower()
    if not cleaned:
        return ""
    if "://" in cleaned:
        cleaned = urlparse(cleaned).netloc or ""
    cleaned = cleaned.split("/", 1)[0].split(":", 1)[0]
    while cleaned.startswith("*.") or cleaned.startswith("."):
        cleaned = cleaned[2:] if cleaned.startswith("*.") else cleaned[1:]
    if cleaned.startswith("www."):
        cleaned = cleaned[4:]
    return cleaned


def parse_domain_list(values: Sequence[str] | str | None) -> list[str]:
    """Parse comma/whitespace separated or list domain entries into unique normalized suffixes."""
    if values is None:
        return []
    raw_items: list[str] = []
    if isinstance(values, str):
        raw_items = re.split(r"[\s,;]+", values)
    else:
        for item in values:
            raw_items.extend(re.split(r"[\s,;]+", str(item or "")))
    out: list[str] = []
    for item in raw_items:
        norm = normalize_domain_entry(item)
        if norm and norm not in out:
            out.append(norm)
    return out


def is_allowed_legal_url(url: str, allowed_domains: Sequence[str] | None = None) -> bool:
    """Return True if url is http(s) and its hostname matches the authoritative allow-list."""
    try:
        parsed = urlparse((url or "").strip())
    except ValueError:
        return False
    if parsed.scheme not in ("http", "https"):
        return False
    host = (parsed.hostname or "").lower().rstrip(".")
    if not host:
        return False
    domains = list(allowed_domains) if allowed_domains else list(DEFAULT_AUTHORITATIVE_LEGAL_DOMAINS)
    for entry in domains:
        dom = normalize_domain_entry(entry)
        if dom and (host == dom or host.endswith("." + dom)):
            return True
    return False


def _is_cloud_url(base_url: str) -> bool:
    host = (urlparse(base_url).hostname or "").lower()
    return host == "firecrawl.dev" or host.endswith(".firecrawl.dev")


def _validate_base_url(value: str) -> str:
    cleaned = (value or "").strip().rstrip("/")
    for suffix in ("/v2/search", "/v1/search", "/v2", "/v1"):
        if cleaned.endswith(suffix):
            cleaned = cleaned[: -len(suffix)]
            break
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(
            f"Invalid Firecrawl api_base_url '{value}': must start with http:// or https://"
        )
    return cleaned


class FirecrawlConfigPublic(BaseModel):
    """Public-safe Firecrawl configuration (API key always masked)."""

    enabled: bool = True
    api_base_url: str = FIRECRAWL_CLOUD_BASE_URL
    is_cloud: bool = True
    has_api_key: bool = False
    api_key_masked: str = ""
    allowed_domains: list[str] = Field(default_factory=list)
    effective_allowed_domains: list[str] = Field(default_factory=list)
    max_results: int = 3
    timeout_seconds: float = 20.0
    is_configured: bool = False
    is_active: bool = False
    source: Literal["database", "env", "unconfigured"] = "unconfigured"
    updated_at: datetime | None = None


class FirecrawlConfig(BaseModel):
    """Runtime Firecrawl search configuration."""

    enabled: bool = True
    api_base_url: str = FIRECRAWL_CLOUD_BASE_URL
    api_key: str = ""
    allowed_domains: list[str] = Field(default_factory=list)
    max_results: int = Field(default=3, ge=1, le=10)
    timeout_seconds: float = Field(default=20.0, gt=0.0, le=120.0)
    source: Literal["database", "env", "unconfigured"] = "unconfigured"
    updated_at: datetime | None = None

    @property
    def is_cloud(self) -> bool:
        return _is_cloud_url(self.api_base_url)

    @property
    def is_configured(self) -> bool:
        """Credentials/URL present (Cloud requires a key; self-hosted may be keyless)."""
        if not self.api_base_url.strip():
            return False
        if self.is_cloud:
            return bool(self.api_key.strip())
        return True

    @property
    def is_active(self) -> bool:
        return self.enabled and self.is_configured

    @property
    def effective_allowed_domains(self) -> list[str]:
        return list(self.allowed_domains) or list(DEFAULT_AUTHORITATIVE_LEGAL_DOMAINS)

    def to_public(self) -> FirecrawlConfigPublic:
        return FirecrawlConfigPublic(
            enabled=self.enabled,
            api_base_url=self.api_base_url,
            is_cloud=self.is_cloud,
            has_api_key=bool(self.api_key.strip()),
            api_key_masked=mask_api_key(self.api_key),
            allowed_domains=list(self.allowed_domains),
            effective_allowed_domains=self.effective_allowed_domains,
            max_results=self.max_results,
            timeout_seconds=self.timeout_seconds,
            is_configured=self.is_configured,
            is_active=self.is_active,
            source=self.source,
            updated_at=self.updated_at,
        )


class FirecrawlConfigUpdate(BaseModel):
    """Payload to create/update Firecrawl configuration.

    ``api_key=None`` keeps the saved key; ``api_key=""`` clears it.
    """

    enabled: bool = True
    api_base_url: str = FIRECRAWL_CLOUD_BASE_URL
    api_key: str | None = None
    allowed_domains: list[str] | str | None = None
    max_results: int = Field(default=3, ge=1, le=10)
    timeout_seconds: float = Field(default=20.0, gt=0.0, le=120.0)

    @field_validator("api_base_url")
    @classmethod
    def _validate_url(cls, value: str) -> str:
        return _validate_base_url(value)

    @field_validator("api_key", mode="before")
    @classmethod
    def _clean_key(cls, value: Any) -> str | None:
        if value is None:
            return None
        return str(value).strip()

    @field_validator("allowed_domains", mode="before")
    @classmethod
    def _clean_domains(cls, value: Any) -> list[str]:
        if value is None:
            return []
        return parse_domain_list(value)


def _config_from_env(settings: Settings) -> FirecrawlConfig:
    base = (settings.firecrawl_api_base_url or FIRECRAWL_CLOUD_BASE_URL).strip()
    try:
        base = _validate_base_url(base)
    except ValueError:
        base = FIRECRAWL_CLOUD_BASE_URL
    cfg = FirecrawlConfig(
        enabled=bool(settings.firecrawl_enabled),
        api_base_url=base,
        api_key=(settings.firecrawl_api_key or "").strip(),
        allowed_domains=parse_domain_list(settings.firecrawl_allowed_domains),
        max_results=min(10, max(1, int(settings.firecrawl_max_results))),
        timeout_seconds=min(120.0, max(1.0, float(settings.firecrawl_timeout_seconds))),
        source="unconfigured",
    )
    # Cloud requires a key; a self-hosted base URL may be keyless.
    if cfg.is_configured:
        cfg.source = "env"
    return cfg


def _row_to_config(row: Sequence[Any], settings: Settings) -> FirecrawlConfig:
    env_cfg = _config_from_env(settings)
    base = str(row[1] or "").strip() or FIRECRAWL_CLOUD_BASE_URL
    try:
        base = _validate_base_url(base)
    except ValueError:
        base = FIRECRAWL_CLOUD_BASE_URL
    db_key = str(row[2] or "").strip()
    # Fall back to the env key when the DB row has none and points at the same endpoint.
    api_key = db_key or (env_cfg.api_key if env_cfg.api_base_url == base else "")
    max_results = int(row[4]) if row[4] is not None else 3
    timeout = float(row[5]) if row[5] is not None else 20.0
    return FirecrawlConfig(
        enabled=bool(row[0]),
        api_base_url=base,
        api_key=api_key,
        allowed_domains=parse_domain_list(list(row[3] or [])),
        max_results=min(10, max(1, max_results)),
        timeout_seconds=min(120.0, max(1.0, timeout)),
        source="database",
        updated_at=row[6] if isinstance(row[6], datetime) else None,
    )


class FirecrawlConfigStore:
    """PostgreSQL-backed firecrawl_config singleton with .env fallback."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()

    async def get_async(self, pool: AsyncConnectionPool) -> FirecrawlConfig:
        row = None
        try:
            async with pool.connection() as conn:
                cur = await conn.execute(_GET_CONFIG_SQL)
                row = await cur.fetchone()
        except Exception as exc:  # table may not exist before migration 004
            logger.debug("firecrawl_config read failed; using env fallback: %s", exc)
            row = None
        if row is not None:
            return _row_to_config(row, self._settings)
        return _config_from_env(self._settings)

    def get_sync(self, pool: ConnectionPool) -> FirecrawlConfig:
        row = None
        try:
            with pool.connection() as conn:
                row = conn.execute(_GET_CONFIG_SQL).fetchone()
        except Exception as exc:
            logger.debug("firecrawl_config read failed; using env fallback: %s", exc)
            row = None
        if row is not None:
            return _row_to_config(row, self._settings)
        return _config_from_env(self._settings)

    async def save_async(
        self, pool: AsyncConnectionPool, update: FirecrawlConfigUpdate
    ) -> FirecrawlConfig:
        resolved_key = update.api_key
        if resolved_key is None:
            existing_key = ""
            try:
                async with pool.connection() as conn:
                    cur = await conn.execute("SELECT api_key FROM firecrawl_config WHERE id = 1")
                    row = await cur.fetchone()
                    if row is not None:
                        existing_key = str(row[0] or "").strip()
            except Exception:
                existing_key = ""
            resolved_key = existing_key
        params = {
            "enabled": update.enabled,
            "api_base_url": update.api_base_url,
            "api_key": resolved_key or "",
            "allowed_domains": list(update.allowed_domains or []),
            "max_results": update.max_results,
            "timeout_seconds": update.timeout_seconds,
        }
        async with pool.connection() as conn:
            async with conn.transaction():
                await conn.execute(_UPSERT_CONFIG_SQL, params)
        return await self.get_async(pool)

    async def clear_async(self, pool: AsyncConnectionPool) -> None:
        async with pool.connection() as conn:
            async with conn.transaction():
                await conn.execute(_DELETE_CONFIG_SQL)


# ---------------------------------------------------------------------------
# REST client
# ---------------------------------------------------------------------------


class FirecrawlSearchHit(BaseModel):
    """Single raw Firecrawl search result."""

    url: str
    title: str = ""
    description: str = ""
    markdown: str = ""
    published_date: str | None = None


class FirecrawlSearchResult(BaseModel):
    """Outcome of a Firecrawl search call (never raises for HTTP/API failures)."""

    query: str
    endpoint: str = ""
    hits: list[FirecrawlSearchHit] = Field(default_factory=list)
    rejected_urls: list[str] = Field(default_factory=list)
    total_results: int = 0
    status_code: int | None = None
    error: str | None = None
    cached: bool = False


class FirecrawlConnectionTestResult(BaseModel):
    """Result of the /settings 'Test Firecrawl Search' button."""

    ok: bool
    endpoint: str = ""
    latency_ms: float = 0.0
    total_results: int = 0
    accepted_results: int = 0
    sample_urls: list[str] = Field(default_factory=list)
    error: str | None = None


def _hit_from_item(item: Any) -> FirecrawlSearchHit | None:
    if not isinstance(item, dict):
        return None
    metadata = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
    url = str(
        item.get("url")
        or metadata.get("sourceURL")
        or metadata.get("url")
        or metadata.get("ogUrl")
        or ""
    ).strip()
    if not url:
        return None
    title = normalize_inline_text(str(item.get("title") or metadata.get("title") or ""))
    description = normalize_inline_text(
        str(item.get("description") or item.get("snippet") or metadata.get("description") or "")
    )
    markdown = str(item.get("markdown") or item.get("content") or "")
    published = (
        item.get("publishedDate")
        or item.get("date")
        or metadata.get("publishedTime")
        or metadata.get("modifiedTime")
        or metadata.get("article:modified_time")
    )
    return FirecrawlSearchHit(
        url=url,
        title=title,
        description=description,
        markdown=markdown,
        published_date=str(published) if published else None,
    )


def parse_firecrawl_search_payload(payload: Any) -> list[FirecrawlSearchHit]:
    """Parse both v2 (``data.web``) and v1 (``data`` list) search response shapes."""
    if not isinstance(payload, dict):
        return []
    data = payload.get("data")
    items: list[Any] = []
    if isinstance(data, list):
        items = data
    elif isinstance(data, dict):
        for key in ("web", "results", "news"):
            value = data.get(key)
            if isinstance(value, list):
                items.extend(value)
    elif isinstance(payload.get("web"), list):
        items = payload["web"]
    hits: list[FirecrawlSearchHit] = []
    seen: set[str] = set()
    for item in items:
        hit = _hit_from_item(item)
        if hit is None or hit.url in seen:
            continue
        seen.add(hit.url)
        hits.append(hit)
    return hits


def _error_excerpt(resp: httpx.Response) -> str:
    try:
        payload = resp.json()
        if isinstance(payload, dict):
            msg = payload.get("error") or payload.get("message") or payload.get("detail")
            if msg:
                return normalize_inline_text(str(msg))[:240]
    except ValueError:
        pass
    return normalize_inline_text(resp.text or "")[:240]


class FirecrawlLegalSearchClient:
    """Minimal Firecrawl Search REST client with v2 -> v1 fallback and domain filtering."""

    def __init__(
        self,
        config: FirecrawlConfig,
        *,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._config = config
        self._http_client = http_client

    @property
    def config(self) -> FirecrawlConfig:
        return self._config

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        key = self._config.api_key.strip()
        if key:
            headers["Authorization"] = f"Bearer {key}"
        return headers

    @staticmethod
    def _payload(query: str, limit: int, scrape: bool, timeout_s: float) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "query": query,
            "limit": limit,
            "country": "US",
        }
        if scrape:
            payload["scrapeOptions"] = {
                "formats": ["markdown"],
                "onlyMainContent": True,
            }
        payload["timeout"] = int(max(5.0, timeout_s) * 1000)
        return payload

    async def _post(
        self, client: httpx.AsyncClient, url: str, payload: dict[str, Any]
    ) -> httpx.Response:
        return await client.post(url, headers=self._headers(), json=payload)

    async def asearch(
        self,
        query: str,
        *,
        limit: int | None = None,
        scrape: bool = True,
        filter_domains: bool = True,
    ) -> FirecrawlSearchResult:
        cleaned_query = normalize_inline_text(query or "")[:500]
        result = FirecrawlSearchResult(query=cleaned_query)
        if not cleaned_query:
            result.error = "Empty Firecrawl query"
            return result
        if not self._config.is_configured:
            result.error = "Firecrawl is not configured (missing API key or base URL)."
            return result

        n = min(10, max(1, int(limit or self._config.max_results)))
        timeout_s = float(self._config.timeout_seconds)
        payload = self._payload(cleaned_query, n, scrape, timeout_s)
        base = self._config.api_base_url.rstrip("/")
        endpoints = [f"{base}/v2/search", f"{base}/v1/search"]

        owns = self._http_client is None
        client = self._http_client or httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_s + 10.0, connect=10.0)
        )
        try:
            resp: httpx.Response | None = None
            for idx, endpoint in enumerate(endpoints):
                try:
                    resp = await self._post(client, endpoint, payload)
                except (httpx.HTTPError, asyncio.TimeoutError) as exc:
                    result.endpoint = endpoint
                    result.error = f"Firecrawl request failed: {type(exc).__name__}: {exc}"[:300]
                    return result
                result.endpoint = endpoint
                result.status_code = resp.status_code
                if resp.status_code == 404 and idx == 0:
                    # Older self-hosted instances only expose /v1/search.
                    continue
                break
            assert resp is not None
            if resp.status_code != 200:
                hint = {
                    401: "invalid or missing API key",
                    402: "insufficient Firecrawl credits",
                    403: "forbidden",
                    408: "search timed out",
                    429: "rate limited",
                }.get(resp.status_code, "")
                excerpt = _error_excerpt(resp)
                result.error = (
                    f"Firecrawl HTTP {resp.status_code}"
                    + (f" ({hint})" if hint else "")
                    + (f": {excerpt}" if excerpt else "")
                )
                return result
            try:
                body = resp.json()
            except ValueError:
                result.error = "Firecrawl returned a non-JSON response"
                return result
            if isinstance(body, dict) and body.get("success") is False:
                result.error = f"Firecrawl error: {body.get('error') or 'unknown'}"[:300]
                return result
            hits = parse_firecrawl_search_payload(body)
            result.total_results = len(hits)
            allowed = self._config.effective_allowed_domains
            for hit in hits:
                if not filter_domains or is_allowed_legal_url(hit.url, allowed):
                    result.hits.append(hit)
                else:
                    result.rejected_urls.append(hit.url)
            return result
        finally:
            if owns:
                await client.aclose()

    async def atest_connection(
        self, query: str = "5 U.S.C. 553 rulemaking notice and comment"
    ) -> FirecrawlConnectionTestResult:
        t0 = time.perf_counter()
        res = await self.asearch(query, limit=3, scrape=False)
        latency = round((time.perf_counter() - t0) * 1000.0, 2)
        return FirecrawlConnectionTestResult(
            ok=res.error is None,
            endpoint=res.endpoint,
            latency_ms=latency,
            total_results=res.total_results,
            accepted_results=len(res.hits),
            sample_urls=[h.url for h in res.hits[:3]],
            error=res.error,
        )


# ---------------------------------------------------------------------------
# Markdown cleanup & legal normalization
# ---------------------------------------------------------------------------

_MD_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_MD_LINK_RE = re.compile(r"\[([^\]]*)\]\((?:[^()]|\([^)]*\))*\)")
_BARE_URL_RE = re.compile(r"https?://\S+")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_BOILERPLATE_RE = re.compile(
    r"^(skip to (main )?content|menu|search|log ?in|sign ?in|sign up|subscribe|share|print|"
    r"cookie|accept( all)?( cookies)?|privacy policy|terms of (use|service)|back to top|"
    r"toggle navigation|navigation|home|next|previous|prev|close|©.*|copyright.*|"
    r"follow us.*|contact us|about us|help|feedback|advertisement)$",
    re.IGNORECASE,
)


def clean_markdown(markdown: str, *, max_chars: int = MAX_CONTENT_CHARS) -> str:
    """Strip Markdown images/links/navigation boilerplate while keeping statutory text."""
    if not markdown:
        return ""
    text = markdown.replace("\r\n", "\n").replace("\r", "\n")
    text = _MD_IMAGE_RE.sub(" ", text)
    text = _MD_LINK_RE.sub(lambda m: m.group(1), text)
    text = _HTML_TAG_RE.sub(" ", text)
    kept: list[str] = []
    for raw_line in text.split("\n"):
        line = raw_line.strip()
        line = re.sub(r"^#{1,6}\s*", "", line)
        line = re.sub(r"^[*\-+]\s+", "- ", line)
        line = line.replace("**", "").replace("__", "")
        line = _BARE_URL_RE.sub("", line).strip()
        if not line:
            if kept and kept[-1] != "":
                kept.append("")
            continue
        bare = line.lstrip("- ").strip(" |:>")
        if not bare or _BOILERPLATE_RE.match(bare):
            continue
        if re.fullmatch(r"[|\-:\s]+", line):  # markdown table separators
            continue
        if len(bare) <= 2:
            continue
        kept.append(line)
    cleaned = "\n".join(kept).strip()
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    if len(cleaned) > max_chars:
        cut = cleaned[:max_chars]
        ws = cut.rfind("\n")
        cleaned = cut[:ws] if ws > max_chars // 2 else cut
    return cleaned.strip()


_STATE_SLUGS: dict[str, str] = {
    entry.name.lower().replace(" ", "-"): entry.jurisdiction for entry in STATE_REGISTRY.values()
}
_STATE_COMPACT: dict[str, str] = {
    entry.name.lower().replace(" ", ""): entry.jurisdiction for entry in STATE_REGISTRY.values()
}
_STATE_CODE_TO_JUR: dict[str, str] = {
    code.lower(): entry.jurisdiction for code, entry in STATE_REGISTRY.items()
}
# Well-known official state legislature hosts that do not contain the state name/code.
_STATE_HOST_HINTS: dict[str, str] = {
    "nysenate.gov": "US-NY",
    "nyassembly.gov": "US-NY",
    "leginfo.legislature.ca.gov": "US-CA",
    "flsenate.gov": "US-FL",
    "leg.state.fl.us": "US-FL",
    "ilga.gov": "US-IL",
    "malegislature.gov": "US-MA",
    "mgaleg.maryland.gov": "US-MD",
    "capitol.texas.gov": "US-TX",
    "sos.state.tx.us": "US-TX",
    "legis.ga.gov": "US-GA",
    "revisor.mn.gov": "US-MN",
    "le.utah.gov": "US-UT",
    "lis.virginia.gov": "US-VA",
    "law.lis.virginia.gov": "US-VA",
    "palegis.us": "US-PA",
    "mass.gov": "US-MA",
}
# State codes that are not safe to read from a bare "<xx>.gov" label (see _FEDERAL_HOSTS).
_AMBIGUOUS_GOV_STATE_LABELS: frozenset[str] = frozenset({"va"})


def detect_jurisdiction_from_url(url: str) -> str | None:
    """Best-effort jurisdiction detection from a legal source URL; None if ambiguous."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    path = (parsed.path or "").lower()
    if host.startswith("www."):
        host = host[4:]

    if host.endswith("law.cornell.edu"):
        if path.startswith(("/uscode/", "/cfr/", "/supremecourt/", "/supct/", "/constitution/")):
            return "US-FED"
        m = re.match(r"^/regulations/([a-z\-]+)", path)
        if m and m.group(1) in _STATE_SLUGS:
            return _STATE_SLUGS[m.group(1)]
        return None
    if host.endswith("law.justia.com"):
        m = re.match(r"^/(?:codes|regulations|constitution)/([a-z\-]+)", path)
        if m:
            slug = m.group(1)
            if slug in ("us", "federal", "us-code", "cfr"):
                return "US-FED"
            if slug in _STATE_SLUGS:
                return _STATE_SLUGS[slug]
        if path.startswith("/cases/federal/"):
            return "US-FED"
        m = re.match(r"^/cases/([a-z\-]+)", path)
        if m and m.group(1) in _STATE_SLUGS:
            return _STATE_SLUGS[m.group(1)]
        return None
    if host.endswith("public.law"):
        sub = host[: -len("public.law")].rstrip(".")
        if sub in _STATE_COMPACT:
            return _STATE_COMPACT[sub]
        sub_slug = sub.replace("_", "-")
        if sub_slug in _STATE_SLUGS:
            return _STATE_SLUGS[sub_slug]
        return None
    for fed in _FEDERAL_HOSTS:
        if host == fed or host.endswith("." + fed):
            return "US-FED"
    for hint, jur in _STATE_HOST_HINTS.items():
        if host == hint or host.endswith("." + hint):
            return jur
    labels = host.split(".")
    # e.g. legislature.mi.gov, dos.ny.gov, in.gov, www.legis.state.ak.us
    if len(labels) >= 2 and labels[-1] in ("gov", "us"):
        candidate = labels[-2]
        if (
            candidate in _STATE_CODE_TO_JUR
            and not (labels[-1] == "gov" and candidate in _AMBIGUOUS_GOV_STATE_LABELS)
        ):
            return _STATE_CODE_TO_JUR[candidate]
    for label in labels:
        # Exact label match catches short names (ohio, iowa, utah: codes.ohio.gov).
        if label in _STATE_COMPACT:
            return _STATE_COMPACT[label]
    for label in labels:
        # Longest names first so "westvirginia" is not read as "virginia", "arkansas" as "kansas".
        for compact, jur in sorted(_STATE_COMPACT.items(), key=lambda kv: -len(kv[0])):
            if len(compact) >= 5 and compact in label:
                return jur
    return None


def _citation_from_url(url: str) -> str | None:
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    path = parsed.path or ""
    if host.endswith("law.cornell.edu"):
        m = re.match(r"^/uscode/text/(\d+)/([0-9A-Za-z.\-]+)", path)
        if m:
            return f"{int(m.group(1))} U.S.C. § {m.group(2)}"
        m = re.match(r"^/cfr/text/(\d+)/(part-)?([0-9A-Za-z.\-]+)", path)
        if m:
            if m.group(2):
                return f"{int(m.group(1))} C.F.R. Part {m.group(3)}"
            return f"{int(m.group(1))} C.F.R. § {m.group(3)}"
    if host.endswith("uscode.house.gov"):
        m = re.search(r"title(\d+)-section([0-9A-Za-z]+)", f"{path}?{parsed.query}")
        if m:
            return f"{int(m.group(1))} U.S.C. § {m.group(2)}"
    if host.endswith("ecfr.gov"):
        m = re.search(r"/title-(\d+)/.*section-([0-9A-Za-z.\-]+)", path)
        if m:
            return f"{int(m.group(1))} C.F.R. § {m.group(2)}"
        m = re.search(r"/title-(\d+)/.*part-([0-9A-Za-z.\-]+)$", path)
        if m:
            return f"{int(m.group(1))} C.F.R. Part {m.group(2)}"
    return None


_STATE_REG_HINT_RE = re.compile(
    r"\b(regulations?|admin(istrative)?\.? code|code of rules|code regs|rules? of)\b",
    re.IGNORECASE,
)


def _classify_doc(
    url: str, jurisdiction: str, citation: str, title: str
) -> tuple[DocType, str]:
    host = (urlparse(url).hostname or "").lower()
    path = (urlparse(url).path or "").lower()
    lower_cite = citation.lower()
    if "courtlistener.com" in host or "/opinion" in path or "/cases/" in path:
        if jurisdiction == "US-FED":
            sub = "scotus_opinion" if "supremecourt" in host or "/supremecourt/" in path else "federal_court_opinion"
            return DocType.CASE, sub
        return DocType.CASE, "state_court_opinion"
    if "supremecourt.gov" in host:
        return DocType.CASE, "scotus_opinion"
    if jurisdiction == "US-FED":
        if "u.s.c." in lower_cite or "uscode" in host or "/uscode/" in path:
            return DocType.FEDERAL_LAW, "us_code"
        if "c.f.r." in lower_cite or "ecfr" in host or "/cfr/" in path:
            return DocType.FEDERAL_LAW, "cfr"
        if "federalregister.gov" in host or "fed. reg." in lower_cite:
            return DocType.FEDERAL_LAW, "federal_register"
        if "pub. l." in lower_cite or "/plaw/" in path:
            return DocType.FEDERAL_LAW, "public_law"
        return DocType.FEDERAL_LAW, "federal_web_source"
    if "/regulations/" in path or _STATE_REG_HINT_RE.search(f"{title} {citation}"):
        return DocType.STATE_LAW, "state_regulation"
    if "constitution" in path or "constitution" in title.lower():
        return DocType.STATE_LAW, "state_constitution"
    return DocType.STATE_LAW, "state_statute"


def _best_citation(hit: FirecrawlSearchHit, content: str) -> str:
    from_url = _citation_from_url(hit.url)
    if from_url:
        return from_url
    title_cites = extract_citations(hit.title)
    if title_cites:
        return title_cites[0]
    head_cites = extract_citations(content[:1500])
    if head_cites:
        return head_cites[0]
    title = hit.title or hit.description or urlparse(hit.url).path.rsplit("/", 1)[-1] or hit.url
    return normalize_inline_text(title)[:200]


def _canonical_id_for(hit: FirecrawlSearchHit, citation: str) -> str:
    parsed = parse_structured_federal_citation(citation)
    host = (urlparse(hit.url).hostname or "").lower()
    if parsed is not None and host.endswith("law.cornell.edu"):
        # Same id scheme as the Cornell LII on-demand fetcher, so both paths upsert one row.
        return parsed.candidate_canonical_ids[2]
    normalized_url = hit.url.split("#", 1)[0].rstrip("/").lower()
    digest = hashlib.sha256(normalized_url.encode("utf-8")).hexdigest()[:24]
    return f"firecrawl-{digest}"


def _key_terms(query: str) -> list[str]:
    stop = {
        "what", "which", "that", "this", "with", "from", "under", "about", "does", "law", "laws",
        "state", "states", "federal", "statute", "statutes", "govern", "governs", "the", "and",
        "for", "site", "code", "section", "united",
    }
    terms: list[str] = []
    for tok in re.findall(r"[a-z][a-z0-9'\-]{2,}", (query or "").lower()):
        if tok in stop or tok in terms:
            continue
        terms.append(tok)
    return terms[:12]


def best_matching_passage(text: str, query: str, *, max_chars: int = 1400) -> str:
    """Pick the paragraph window that covers the most query terms (falls back to the head)."""
    if not text:
        return ""
    terms = _key_terms(query)
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if not paragraphs or not terms:
        return text[:max_chars]
    best_idx, best_score = 0, -1.0
    for idx, para in enumerate(paragraphs):
        window = " ".join(paragraphs[idx : idx + 3]).lower()
        score = sum(1.0 for t in terms if t in window) + min(len(window), 2000) / 20000.0
        if score > best_score:
            best_idx, best_score = idx, score
    passage = "\n\n".join(paragraphs[best_idx : best_idx + 4])
    return passage[:max_chars]


def _verified_hint_jurisdiction(
    hit: FirecrawlSearchHit, content: str, citation: str, jurisdiction_hint: str | None
) -> str | None:
    """Resolve a jurisdiction the URL could not reveal, only when the page itself supports it.

    - A structured federal citation (``5 U.S.C. § 553``) means US-FED.
    - A state hint is accepted only if the page title/description/opening names that state.
    - A US-FED hint is accepted for ``.gov`` hosts or pages that cite the U.S. Code / C.F.R.
    Anything else returns None so the hit is skipped instead of being mislabelled.
    """
    if parse_structured_federal_citation(citation) is not None:
        return "US-FED"
    if not jurisdiction_hint:
        return None
    head = f"{hit.title}\n{hit.description}\n{content[:1500]}"
    if jurisdiction_hint == "US-FED":
        host = (urlparse(hit.url).hostname or "").lower()
        if host.endswith(".gov") or re.search(r"\bU\.\s?S\.\s?C\.|\bC\.\s?F\.\s?R\.", head):
            return "US-FED"
        return None
    code = jurisdiction_hint.split("-", 1)[-1]
    entry = STATE_REGISTRY.get(code)
    if entry is None:
        return None
    if re.search(rf"\b{re.escape(entry.name)}\b", head, re.IGNORECASE):
        return jurisdiction_hint
    return None


def hit_to_raw_record(
    hit: FirecrawlSearchHit,
    *,
    query: str,
    jurisdiction_hint: str | None,
) -> RawLegalRecord | None:
    """Convert a Firecrawl hit into a RawLegalRecord, or None if content is too thin."""
    content = clean_markdown(hit.markdown)
    if len(content) < MIN_CONTENT_CHARS:
        desc = normalize_inline_text(hit.description)
        if len(desc) < MIN_CONTENT_CHARS:
            return None
        content = desc
    citation = _best_citation(hit, content)
    jurisdiction = detect_jurisdiction_from_url(hit.url)
    if jurisdiction is None:
        jurisdiction = _verified_hint_jurisdiction(hit, content, citation, jurisdiction_hint)
        if jurisdiction is None:
            # Never label an unverifiable page as some jurisdiction's law.
            return None
    doc_type, doc_subtype = _classify_doc(hit.url, jurisdiction, citation, hit.title)
    title = hit.title or citation
    published = parse_http_or_iso_date(hit.published_date) if hit.published_date else None
    host = (urlparse(hit.url).hostname or "").lower()
    return RawLegalRecord(
        jurisdiction=jurisdiction,
        doc_type=doc_type,
        doc_subtype=doc_subtype,
        raw_identifier=_canonical_id_for(hit, citation),
        citation=citation,
        title=title[:500],
        effective_or_decision_date=published,
        source_name=FIRECRAWL_SOURCE_NAME,
        source_url=hit.url,
        court_or_agency=host or None,
        summary=normalize_inline_text(hit.description)[:600],
        content_text=content,
        raw_metadata={
            "retrieved_via": "firecrawl",
            "firecrawl_query": query,
            "source_host": host,
            "jurisdiction_hint": jurisdiction_hint,
            "fetched_at": date.today().isoformat(),
        },
    )


# ---------------------------------------------------------------------------
# Search + persist service with single-flight and TTL cache
# ---------------------------------------------------------------------------


class FirecrawlPersistOutcome(BaseModel):
    """Result of a search-and-persist pass."""

    query: str
    jurisdiction_hint: str | None = None
    documents: list[NormalizedLegalDocument] = Field(default_factory=list)
    document_ids: list[int] = Field(default_factory=list)
    inserted: int = 0
    updated: int = 0
    unchanged: int = 0
    rejected_urls: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    cached: bool = False


@dataclass
class _LoopState:
    locks: dict[tuple[str, str, str], asyncio.Lock] = field(default_factory=dict)
    cache: dict[tuple[str, str, str], tuple[float, FirecrawlPersistOutcome]] = field(
        default_factory=dict
    )


_LOOP_STATES: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, _LoopState] = (
    weakref.WeakKeyDictionary()
)


def _loop_state() -> _LoopState:
    loop = asyncio.get_running_loop()
    state = _LOOP_STATES.get(loop)
    if state is None:
        state = _LoopState()
        _LOOP_STATES[loop] = state
    return state


def clear_firecrawl_cache() -> None:
    """Drop the per-event-loop query cache (used by tests and config changes)."""
    try:
        state = _loop_state()
    except RuntimeError:
        return
    state.cache.clear()


PersistHook = Callable[[list[int]], Awaitable[None] | None]


class FirecrawlLegalSearchService:
    """Search Firecrawl, keep only authoritative legal pages, normalize and upsert into PostgreSQL."""

    def __init__(
        self,
        pool: AsyncConnectionPool,
        config: FirecrawlConfig,
        *,
        client: FirecrawlLegalSearchClient | None = None,
        repository: AsyncLegalDocumentRepository | None = None,
        on_persisted: PersistHook | None = None,
        cache_ttl_seconds: float = QUERY_CACHE_TTL_SECONDS,
    ) -> None:
        self._pool = pool
        self._config = config
        self._client = client or FirecrawlLegalSearchClient(config)
        self._repository = repository or AsyncLegalDocumentRepository(pool)
        self._on_persisted = on_persisted
        self._ttl = cache_ttl_seconds

    @property
    def config(self) -> FirecrawlConfig:
        return self._config

    async def _lookup_ids(self, docs: Sequence[NormalizedLegalDocument]) -> list[int]:
        if not docs:
            return []
        params = {
            "jurs": [d.jurisdiction for d in docs],
            "types": [str(d.doc_type) for d in docs],
            "cids": [d.canonical_id for d in docs],
        }
        async with self._pool.connection() as conn:
            cur = await conn.execute(_LOOKUP_IDS_SQL, params)
            rows = await cur.fetchall()
        by_key = {(r[1], str(r[2]), r[3]): int(r[0]) for r in rows}
        out: list[int] = []
        for d in docs:
            doc_id = by_key.get((d.jurisdiction, str(d.doc_type), d.canonical_id))
            if doc_id is not None and doc_id not in out:
                out.append(doc_id)
        return out

    async def search_and_persist(
        self,
        query: str,
        *,
        jurisdiction_hint: str | None = None,
        limit: int | None = None,
    ) -> FirecrawlPersistOutcome:
        cleaned = normalize_inline_text(query or "")
        key = (self._config.api_base_url, cleaned.lower(), jurisdiction_hint or "")
        state = _loop_state()

        cached = state.cache.get(key)
        if cached is not None and (time.monotonic() - cached[0]) < self._ttl:
            return cached[1].model_copy(update={"cached": True})

        lock = state.locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            state.locks[key] = lock

        async with lock:
            cached = state.cache.get(key)
            if cached is not None and (time.monotonic() - cached[0]) < self._ttl:
                return cached[1].model_copy(update={"cached": True})

            outcome = FirecrawlPersistOutcome(query=cleaned, jurisdiction_hint=jurisdiction_hint)
            result = await self._client.asearch(cleaned, limit=limit)
            outcome.rejected_urls = list(result.rejected_urls)
            if result.error:
                outcome.errors.append(result.error)
                # Do not cache transient failures (timeouts, 429, 5xx): allow a retry next time.
                return outcome

            raws: list[RawLegalRecord] = []
            for hit in result.hits:
                try:
                    raw = hit_to_raw_record(hit, query=cleaned, jurisdiction_hint=jurisdiction_hint)
                except Exception as exc:  # invalid URL etc.
                    outcome.errors.append(f"Skipped {hit.url}: {exc}"[:300])
                    continue
                if raw is None:
                    outcome.errors.append(f"Skipped {hit.url}: content too short")
                    continue
                raws.append(raw)

            norm = ValidationNormalizerAgent().normalize_batch(raws)
            for rej in norm.rejected:
                outcome.errors.append(
                    f"Normalization rejected {rej.get('source_url')}: {rej.get('error')}"[:300]
                )
            if norm.documents:
                try:
                    stats = await self._repository.upsert_batch(norm.documents)
                    outcome.inserted = stats.inserted
                    outcome.updated = stats.updated
                    outcome.unchanged = stats.unchanged
                    outcome.documents = list(norm.documents)
                    outcome.document_ids = await self._lookup_ids(norm.documents)
                except Exception as exc:
                    outcome.errors.append(f"PostgreSQL upsert failed: {exc}"[:300])
                    return outcome

            state.cache[key] = (time.monotonic(), outcome)
            if outcome.document_ids and (outcome.inserted or outcome.updated) and self._on_persisted:
                try:
                    maybe = self._on_persisted(list(outcome.document_ids))
                    if asyncio.iscoroutine(maybe):
                        await maybe
                except Exception as exc:
                    logger.warning("Firecrawl post-persist hook failed: %s", exc)
            return outcome
