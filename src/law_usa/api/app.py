from __future__ import annotations

import asyncio
import gzip
import hmac
import io
import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse
from psycopg_pool import AsyncConnectionPool
from pydantic import BaseModel, Field, ValidationError

from law_usa.ai.analyst import (
    ChatMessage,
    LegalAnalysisBrief,
    LegalAnalystAgent,
)
from law_usa.ai.packer import EvidencePack, EvidencePacker, EvidencePackRequest
from law_usa.config import Settings, get_settings
from law_usa.db.pool import create_async_pool
from law_usa.embeddings.client import (
    EmbeddingConnectionTestResult,
    ExternalEmbeddingClient,
    ExternalEmbeddingError,
)
from law_usa.embeddings.config_store import (
    EmbeddingConfigPublic,
    EmbeddingConfigStore,
    EmbeddingConfigUpdate,
    EmbeddingProviderConfig,
)
from law_usa.embeddings.indexer import (
    BackfillProgress,
    EmbeddingIndexer,
    EmbeddingStatusReport,
    ensure_hnsw_index_async,
)
from law_usa.db.repository import AsyncLegalDocumentRepository
from law_usa.models import DocType, NormalizedLegalDocument
from law_usa.sources.firecrawl import (
    FirecrawlConfig,
    FirecrawlConfigPublic,
    FirecrawlConfigStore,
    FirecrawlConfigUpdate,
    FirecrawlConnectionTestResult,
    FirecrawlLegalSearchClient,
    clear_firecrawl_cache,
)
from law_usa.retrieval.retriever import (
    DEFAULT_STATEMENT_TIMEOUT_MS,
    AsyncLegalEvidenceRetriever,
    CoverageStats,
    EvidenceItem,
    EvidenceQuery,
    EvidenceSearchResponse,
    RetrievalTimeoutError,
    SearchMode,
    SemanticSearchUnavailableError,
)

logger = logging.getLogger(__name__)

_LOCAL_CLIENT_HOSTS = frozenset({"127.0.0.1", "::1", "localhost", "testclient"})
_SETTINGS_TEMPLATE_PATH = Path(__file__).resolve().parent / "templates" / "settings.html"
_CHAT_TEMPLATE_PATH = Path(__file__).resolve().parent / "templates" / "chat.html"


class CitationLookupResponse(BaseModel):
    """Response payload for citation lookup endpoint."""

    citation: str
    count: int
    items: list[EvidenceItem]


class AnalyzeLegalRequest(BaseModel):
    """Request payload for the interactive AI Legal Q&A verification endpoint."""

    question: str = Field(min_length=1, max_length=4000)
    history: list[ChatMessage] = Field(default_factory=list, max_length=20)
    jurisdictions: list[str] | None = None
    doc_types: list[DocType] | None = None
    search_mode: SearchMode = SearchMode.AUTO
    semantic_weight: float = Field(default=0.5, ge=0.0, le=1.0)
    max_tokens: int = Field(default=3500, ge=500, le=16000)
    per_branch_limit: int = Field(default=6, ge=1, le=20)
    use_llm: bool = True
    use_firecrawl: bool = True


class AIStatusResponse(BaseModel):
    """Public-safe status of .env Chat LLM, pgvector embeddings, and legal corpus."""

    llm_configured: bool
    llm_model: str = ""
    llm_base_url: str = ""
    embedding_configured: bool
    embedding_model: str = ""
    embedded_documents: int = 0
    total_documents: int = 0
    states_represented: int = 0
    total_states: int = 50
    firecrawl_configured: bool = False
    firecrawl_enabled: bool = False


class EmbeddingBackfillRequest(BaseModel):
    """Request payload to trigger incremental pgvector embedding backfill."""

    limit: int = Field(default=0, ge=0, le=500000)
    doc_batch_size: int = Field(default=32, ge=1, le=256)
    jurisdictions: list[str] | None = None
    doc_types: list[DocType] | None = None
    wait: bool = False
    priority_order: bool = True
    concurrency: int = Field(default=1, ge=1, le=6)
    resilient: bool | None = None  # default: True for background jobs, False when wait=True
    # default: 8 when wait=True; 60 for background jobs (~2h of provider outage at the 120s backoff cap)
    max_consecutive_failures: int | None = Field(default=None, ge=1, le=200)


MAX_IMPORT_ITEMS = 500
MAX_IMPORT_BODY_BYTES = 128 * 1024 * 1024


class DocumentImportResponse(BaseModel):
    """Result of an authenticated bulk document import batch."""

    received: int = 0
    inserted: int = 0
    updated: int = 0
    unchanged: int = 0
    rejected: int = 0
    errors: list[str] = Field(default_factory=list)
    analyzed: bool = False
    total_documents: int | None = None


def _decode_import_body(raw: bytes, content_encoding: str) -> Any:
    encoding = (content_encoding or "").strip().lower()
    data = raw
    if encoding in ("gzip", "x-gzip") or raw[:2] == b"\x1f\x8b":
        try:
            with gzip.GzipFile(fileobj=io.BytesIO(raw)) as gz:
                data = gz.read(MAX_IMPORT_BODY_BYTES + 1)
        except (OSError, EOFError) as exc:
            raise HTTPException(status_code=400, detail=f"Invalid gzip body: {exc}") from exc
        if len(data) > MAX_IMPORT_BODY_BYTES:
            raise HTTPException(status_code=413, detail="Decompressed import body too large")
    elif encoding not in ("", "identity"):
        raise HTTPException(status_code=415, detail=f"Unsupported Content-Encoding: {encoding}")
    try:
        return json.loads(data)
    except (ValueError, UnicodeDecodeError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid JSON body: {exc}") from exc


class EmbeddingBackfillTriggerResponse(BaseModel):
    """Response returned when triggering an embedding backfill job."""

    status: str
    message: str
    docs_processed: int | None = None
    chunks_upserted: int | None = None
    hnsw_index_name: str | None = None


def _split_csv_list(values: list[str] | None) -> list[str] | None:
    if not values:
        return None
    parts: list[str] = []
    for item in values:
        for token in item.split(","):
            cleaned = token.strip()
            if cleaned:
                parts.append(cleaned)
    return parts or None


def _enforce_admin_access(request: Request, settings: Settings) -> None:
    expected_tokens = [
        tok
        for tok in (
            (settings.admin_api_token or "").strip(),
            (settings.admin_api_token_secondary or "").strip(),
        )
        if tok
    ]
    if expected_tokens:
        provided = (request.headers.get("X-Admin-Token") or "").strip()
        if not provided or not any(
            hmac.compare_digest(provided.encode("utf-8"), tok.encode("utf-8"))
            for tok in expected_tokens
        ):
            raise HTTPException(
                status_code=403,
                detail="Invalid or missing X-Admin-Token header.",
            )
        return

    client_host = request.client.host if request.client else ""
    if client_host and client_host not in _LOCAL_CLIENT_HOSTS:
        raise HTTPException(
            status_code=403,
            detail=(
                "Configuration mutations are restricted to localhost unless "
                "ADMIN_API_TOKEN is configured."
            ),
        )


def create_app(
    settings: Settings | None = None,
    *,
    async_pool: AsyncConnectionPool | None = None,
    statement_timeout_ms: int = DEFAULT_STATEMENT_TIMEOUT_MS,
    embedding_client: ExternalEmbeddingClient | None = None,
) -> FastAPI:
    """Create and configure the FastAPI legal evidence retrieval application."""
    resolved_settings = settings or get_settings()
    owns_pool = async_pool is None
    config_store = EmbeddingConfigStore(resolved_settings)
    firecrawl_store = FirecrawlConfigStore(resolved_settings)
    packer = EvidencePacker()

    def _make_retriever(pool: AsyncConnectionPool) -> AsyncLegalEvidenceRetriever:
        return AsyncLegalEvidenceRetriever(
            pool,
            statement_timeout_ms=statement_timeout_ms,
            settings=resolved_settings,
            config_store=config_store,
            embedding_client=embedding_client,
        )

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
        if owns_pool:
            pool = create_async_pool(
                resolved_settings.database_url,
                min_size=resolved_settings.db_pool_min_size,
                max_size=resolved_settings.db_pool_max_size,
            )
            await pool.open()
            fastapi_app.state.pool = pool
            fastapi_app.state.retriever = _make_retriever(pool)
        try:
            yield
        finally:
            bg_task: asyncio.Task[Any] | None = getattr(
                fastapi_app.state, "backfill_task", None
            )
            if bg_task is not None and not bg_task.done():
                bg_task.cancel()
            for embed_task in list(getattr(fastapi_app.state, "embed_tasks", set())):
                if not embed_task.done():
                    embed_task.cancel()
            if owns_pool and getattr(fastapi_app.state, "pool", None) is not None:
                await fastapi_app.state.pool.close()
                fastapi_app.state.pool = None
                fastapi_app.state.retriever = None

    fastapi_app = FastAPI(
        title="US Legal & Case Evidence Retrieval API",
        version="0.2.0",
        description=(
            "Fast PostgreSQL + pgvector hybrid retrieval interface over US federal laws, "
            "50-state laws, and recent/historical US lawsuits and cases."
        ),
        lifespan=lifespan,
    )
    fastapi_app.state.settings = resolved_settings
    fastapi_app.state.pool = async_pool
    fastapi_app.state.retriever = (
        _make_retriever(async_pool) if async_pool is not None else None
    )
    fastapi_app.state.backfill_task = None
    fastapi_app.state.backfill_progress = None
    fastapi_app.state.embed_tasks = set()

    def _make_embed_scheduler(app_state: Any, pool: AsyncConnectionPool) -> Any:
        """Return a fire-and-forget scheduler that embeds freshly fetched documents."""

        def _schedule(document_ids: list[int]) -> None:
            if not document_ids:
                return
            indexer = EmbeddingIndexer(
                resolved_settings,
                config_store=config_store,
                client=embedding_client,
            )

            async def _run() -> None:
                try:
                    await indexer.embed_document_ids_async(pool, document_ids)
                except Exception as exc:
                    logger.warning("Auto-embedding of fetched documents failed: %s", exc)
                finally:
                    retriever = getattr(app_state, "retriever", None)
                    if retriever is not None:
                        retriever.invalidate_embedding_cache()

            task = asyncio.create_task(_run())
            tasks: set[asyncio.Task[Any]] = app_state.embed_tasks
            tasks.add(task)
            task.add_done_callback(tasks.discard)

        return _schedule

    async def _ensure_pool(request: Request) -> AsyncConnectionPool:
        pool: AsyncConnectionPool | None = getattr(request.app.state, "pool", None)
        if pool is not None:
            return pool

        lock: asyncio.Lock | None = getattr(request.app.state, "_pool_lock", None)
        if lock is None:
            lock = asyncio.Lock()
            request.app.state._pool_lock = lock

        async with lock:
            pool = getattr(request.app.state, "pool", None)
            if pool is None:
                pool = create_async_pool(
                    resolved_settings.database_url,
                    min_size=resolved_settings.db_pool_min_size,
                    max_size=resolved_settings.db_pool_max_size,
                )
                await pool.open()
                request.app.state.pool = pool
                request.app.state.retriever = _make_retriever(pool)
        return pool

    async def get_retriever(request: Request) -> AsyncLegalEvidenceRetriever:
        retriever: AsyncLegalEvidenceRetriever | None = getattr(
            request.app.state, "retriever", None
        )
        if retriever is not None:
            return retriever
        await _ensure_pool(request)
        return request.app.state.retriever  # type: ignore[no-any-return]

    @fastapi_app.exception_handler(RetrievalTimeoutError)
    async def _handle_retrieval_timeout(
        request: Request, exc: RetrievalTimeoutError
    ) -> JSONResponse:
        return JSONResponse(status_code=504, content={"detail": str(exc)})

    @fastapi_app.exception_handler(SemanticSearchUnavailableError)
    async def _handle_semantic_unavailable(
        request: Request, exc: SemanticSearchUnavailableError
    ) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @fastapi_app.exception_handler(ExternalEmbeddingError)
    async def _handle_external_embedding_error(
        request: Request, exc: ExternalEmbeddingError
    ) -> JSONResponse:
        return JSONResponse(status_code=502, content={"detail": str(exc)})

    @fastapi_app.get("/health")
    async def health(request: Request) -> JSONResponse:
        try:
            pool = await _ensure_pool(request)
            async with pool.connection() as conn:
                await conn.execute("SELECT 1")
            return JSONResponse(
                status_code=200,
                content={"status": "ok", "database": "ok"},
            )
        except Exception as exc:
            return JSONResponse(
                status_code=503,
                content={
                    "status": "error",
                    "database": "unavailable",
                    "detail": str(exc),
                },
            )

    @fastapi_app.get("/", response_class=HTMLResponse)
    @fastapi_app.get("/ask", response_class=HTMLResponse)
    async def chat_qa_ui() -> HTMLResponse:
        if not _CHAT_TEMPLATE_PATH.is_file():
            raise HTTPException(status_code=404, detail="Chat Q&A UI template missing")
        return HTMLResponse(content=_CHAT_TEMPLATE_PATH.read_text(encoding="utf-8"))

    @fastapi_app.get("/settings", response_class=HTMLResponse)
    async def settings_ui() -> HTMLResponse:
        if not _SETTINGS_TEMPLATE_PATH.is_file():
            raise HTTPException(status_code=404, detail="Settings UI template missing")
        return HTMLResponse(
            content=_SETTINGS_TEMPLATE_PATH.read_text(encoding="utf-8")
        )

    @fastapi_app.get("/v1/ai/status", response_model=AIStatusResponse)
    async def get_ai_status(request: Request) -> AIStatusResponse:
        pool = await _ensure_pool(request)
        retriever = await get_retriever(request)
        indexer = EmbeddingIndexer(
            resolved_settings,
            config_store=config_store,
            client=embedding_client,
        )
        cov, emb, fc_cfg = await asyncio.gather(
            retriever.get_coverage_stats(),
            indexer.get_status_async(pool),
            firecrawl_store.get_async(pool),
        )
        llm_base = (resolved_settings.llm_api_base_url or "").strip().rstrip("/")
        llm_model = (resolved_settings.llm_model or "").strip()
        return AIStatusResponse(
            llm_configured=bool(llm_base and llm_model),
            llm_model=llm_model,
            llm_base_url=llm_base,
            embedding_configured=emb.config.is_configured,
            embedding_model=emb.active_model or emb.config.model_name,
            embedded_documents=emb.embedded_documents,
            total_documents=cov.total_documents,
            states_represented=cov.states_represented,
            total_states=cov.total_states,
            firecrawl_configured=fc_cfg.is_configured,
            firecrawl_enabled=fc_cfg.is_active,
        )

    @fastapi_app.post("/v1/ai/analyze", response_model=LegalAnalysisBrief)
    async def analyze_legal_question(
        body: AnalyzeLegalRequest,
        request: Request,
        retriever: AsyncLegalEvidenceRetriever = Depends(get_retriever),
    ) -> LegalAnalysisBrief:
        pool = await _ensure_pool(request)
        agent = LegalAnalystAgent(
            retriever,
            settings=resolved_settings,
            firecrawl_config_store=firecrawl_store,
            embed_scheduler=_make_embed_scheduler(request.app.state, pool),
        )
        try:
            return await agent.analyze(
                body.question,
                jurisdictions=body.jurisdictions,
                doc_types=body.doc_types,
                search_mode=body.search_mode,
                semantic_weight=body.semantic_weight,
                max_tokens=body.max_tokens,
                per_branch_limit=body.per_branch_limit,
                history=body.history,
                use_llm=body.use_llm,
                use_firecrawl=body.use_firecrawl,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @fastapi_app.get("/v1/config/firecrawl", response_model=FirecrawlConfigPublic)
    async def get_firecrawl_config(request: Request) -> FirecrawlConfigPublic:
        pool = await _ensure_pool(request)
        cfg = await firecrawl_store.get_async(pool)
        return cfg.to_public()

    @fastapi_app.put("/v1/config/firecrawl", response_model=FirecrawlConfigPublic)
    async def update_firecrawl_config(
        update: FirecrawlConfigUpdate,
        request: Request,
    ) -> FirecrawlConfigPublic:
        _enforce_admin_access(request, resolved_settings)
        pool = await _ensure_pool(request)
        saved = await firecrawl_store.save_async(pool, update)
        clear_firecrawl_cache()
        return saved.to_public()

    @fastapi_app.post(
        "/v1/config/firecrawl/test",
        response_model=FirecrawlConnectionTestResult,
    )
    async def test_firecrawl_config(
        request: Request,
        candidate: FirecrawlConfigUpdate | None = None,
    ) -> FirecrawlConnectionTestResult:
        _enforce_admin_access(request, resolved_settings)
        pool = await _ensure_pool(request)
        saved = await firecrawl_store.get_async(pool)
        if candidate is not None:
            resolved_key = (
                candidate.api_key
                if candidate.api_key is not None
                else (saved.api_key if saved.api_base_url == candidate.api_base_url else "")
            )
            probe = FirecrawlConfig(
                enabled=True,
                api_base_url=candidate.api_base_url,
                api_key=resolved_key or "",
                allowed_domains=list(candidate.allowed_domains or []),
                max_results=candidate.max_results,
                timeout_seconds=candidate.timeout_seconds,
                source="database",
            )
        else:
            probe = saved.model_copy(update={"enabled": True})
        if not probe.is_configured:
            return FirecrawlConnectionTestResult(
                ok=False,
                endpoint=probe.api_base_url,
                error="Firecrawl API key is required for Firecrawl Cloud (https://api.firecrawl.dev).",
            )
        return await FirecrawlLegalSearchClient(probe).atest_connection()

    @fastapi_app.post(
        "/v1/admin/documents/import", response_model=DocumentImportResponse
    )
    async def import_documents(request: Request) -> DocumentImportResponse:
        """Idempotently upsert a batch of normalized documents (bulk corpus sync)."""
        _enforce_admin_access(request, resolved_settings)
        raw = await request.body()
        if len(raw) > MAX_IMPORT_BODY_BYTES:
            raise HTTPException(status_code=413, detail="Import body too large")
        payload = _decode_import_body(raw, request.headers.get("Content-Encoding", ""))
        if not isinstance(payload, dict) or not isinstance(payload.get("items"), list):
            raise HTTPException(
                status_code=422, detail="Body must be a JSON object with an 'items' array"
            )
        raw_items: list[Any] = payload["items"]
        if len(raw_items) > MAX_IMPORT_ITEMS:
            raise HTTPException(
                status_code=413,
                detail=f"At most {MAX_IMPORT_ITEMS} documents per import request",
            )
        run_analyze = bool(payload.get("run_analyze", False))

        docs: list[NormalizedLegalDocument] = []
        errors: list[str] = []
        rejected = 0
        for idx, item in enumerate(raw_items):
            try:
                docs.append(NormalizedLegalDocument.model_validate(item))
            except (ValidationError, ValueError, TypeError) as exc:
                rejected += 1
                if len(errors) < 20:
                    ident = item.get("canonical_id") if isinstance(item, dict) else None
                    errors.append(f"item {idx} ({ident}): {str(exc)[:300]}")

        pool = await _ensure_pool(request)
        repo = AsyncLegalDocumentRepository(pool)
        stats = await repo.upsert_batch(docs)
        total_docs: int | None = None
        if run_analyze:
            await repo.analyze_legal_documents()
            async with pool.connection() as conn:
                cur = await conn.execute("SELECT COUNT(*) FROM legal_documents")
                row = await cur.fetchone()
                total_docs = int(row[0]) if row else None
        return DocumentImportResponse(
            received=len(raw_items),
            inserted=stats.inserted,
            updated=stats.updated,
            unchanged=stats.unchanged,
            rejected=rejected,
            errors=errors,
            analyzed=run_analyze,
            total_documents=total_docs,
        )

    @fastapi_app.get(
        "/v1/config/embedding", response_model=EmbeddingConfigPublic
    )
    async def get_embedding_config(request: Request) -> EmbeddingConfigPublic:
        pool = await _ensure_pool(request)
        cfg = await config_store.get_async(pool)
        return cfg.to_public()

    @fastapi_app.put(
        "/v1/config/embedding", response_model=EmbeddingConfigPublic
    )
    async def update_embedding_config(
        update: EmbeddingConfigUpdate,
        request: Request,
    ) -> EmbeddingConfigPublic:
        _enforce_admin_access(request, resolved_settings)
        pool = await _ensure_pool(request)
        saved = await config_store.save_async(pool, update)
        if saved.dimensions is not None:
            try:
                async with pool.connection() as conn:
                    async with conn.transaction():
                        await ensure_hnsw_index_async(
                            conn, saved.model_name, saved.dimensions
                        )
            except Exception as exc:
                logger.warning("Deferred HNSW index creation: %s", exc)
        retriever = await get_retriever(request)
        retriever.invalidate_embedding_cache()
        return saved.to_public()

    @fastapi_app.post(
        "/v1/config/embedding/test",
        response_model=EmbeddingConnectionTestResult,
    )
    async def test_embedding_config(
        request: Request,
        candidate: EmbeddingConfigUpdate | None = None,
    ) -> EmbeddingConnectionTestResult:
        _enforce_admin_access(request, resolved_settings)
        pool = await _ensure_pool(request)
        saved = await config_store.get_async(pool)
        if candidate is not None:
            resolved_key = (
                candidate.api_key if candidate.api_key is not None else saved.api_key
            )
            probe_cfg = EmbeddingProviderConfig(
                api_base_url=candidate.api_base_url,
                api_key=resolved_key or "",
                model_name=candidate.model_name,
                dimensions=candidate.dimensions,
                batch_size=candidate.batch_size,
                timeout_seconds=candidate.timeout_seconds,
                source="database",
            )
        else:
            probe_cfg = saved

        if embedding_client is not None and candidate is None:
            return await embedding_client.atest_connection()
        probe_client = ExternalEmbeddingClient(probe_cfg, max_retries=1)
        return await probe_client.atest_connection()

    @fastapi_app.get(
        "/v1/embeddings/status", response_model=EmbeddingStatusReport
    )
    async def get_embeddings_status(request: Request) -> EmbeddingStatusReport:
        pool = await _ensure_pool(request)
        indexer = EmbeddingIndexer(
            resolved_settings,
            config_store=config_store,
            client=embedding_client,
        )
        report = await indexer.get_status_async(pool)
        progress: BackfillProgress | None = getattr(
            request.app.state, "backfill_progress", None
        )
        if progress is not None:
            report.background_job = progress.model_copy()
        return report

    @fastapi_app.post(
        "/v1/embeddings/backfill",
        response_model=EmbeddingBackfillTriggerResponse,
    )
    async def trigger_embedding_backfill(
        body: EmbeddingBackfillRequest,
        request: Request,
    ) -> EmbeddingBackfillTriggerResponse:
        _enforce_admin_access(request, resolved_settings)
        pool = await _ensure_pool(request)
        cfg = (
            embedding_client.config
            if embedding_client is not None
            else await config_store.get_async(pool)
        )
        if not cfg.is_configured:
            raise HTTPException(
                status_code=400,
                detail="Embedding provider is not configured. Save API Base URL, API Key, and Model Name first.",
            )

        existing_task: asyncio.Task[Any] | None = getattr(
            request.app.state, "backfill_task", None
        )
        if existing_task is not None and not existing_task.done():
            return EmbeddingBackfillTriggerResponse(
                status="running",
                message="An embedding backfill job is already running in the background.",
            )

        indexer = EmbeddingIndexer(
            resolved_settings,
            config_store=config_store,
            client=embedding_client,
        )
        retriever = await get_retriever(request)

        if body.wait:
            report = await indexer.backfill_async(
                pool,
                limit=body.limit,
                doc_batch_size=body.doc_batch_size,
                jurisdictions=body.jurisdictions,
                doc_types=body.doc_types,
                priority_order=body.priority_order,
                concurrency=body.concurrency,
                resilient=bool(body.resilient) if body.resilient is not None else False,
                max_consecutive_failures=body.max_consecutive_failures or 8,
            )
            retriever.invalidate_embedding_cache()
            return EmbeddingBackfillTriggerResponse(
                status=report.status,
                message=f"Embedded {report.docs_processed} docs ({report.chunks_upserted} chunks).",
                docs_processed=report.docs_processed,
                chunks_upserted=report.chunks_upserted,
                hnsw_index_name=report.hnsw_index_name,
            )

        progress = BackfillProgress(priority_order=body.priority_order, status="starting")
        request.app.state.backfill_progress = progress

        async def _bg_run() -> None:
            try:
                await indexer.backfill_async(
                    pool,
                    limit=body.limit,
                    doc_batch_size=body.doc_batch_size,
                    jurisdictions=body.jurisdictions,
                    doc_types=body.doc_types,
                    priority_order=body.priority_order,
                    concurrency=body.concurrency,
                    resilient=body.resilient if body.resilient is not None else True,
                    max_consecutive_failures=body.max_consecutive_failures or 60,
                    progress=progress,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.exception("Background embedding backfill failed: %s", exc)
            finally:
                retriever.invalidate_embedding_cache()

        request.app.state.backfill_task = asyncio.create_task(_bg_run())
        return EmbeddingBackfillTriggerResponse(
            status="started",
            message="Background embedding backfill started. Poll GET /v1/embeddings/status for progress.",
        )

    @fastapi_app.post("/v1/evidence/search", response_model=EvidenceSearchResponse)
    async def search_evidence_post(
        query: EvidenceQuery,
        retriever: AsyncLegalEvidenceRetriever = Depends(get_retriever),
    ) -> EvidenceSearchResponse:
        return await retriever.search(query)

    @fastapi_app.get("/v1/evidence/search", response_model=EvidenceSearchResponse)
    async def search_evidence_get(
        q: str | None = Query(default=None),
        citation: str | None = Query(default=None),
        jurisdiction: list[str] | None = Query(default=None),
        jurisdictions: list[str] | None = Query(default=None),
        doc_type: list[str] | None = Query(default=None),
        doc_types: list[str] | None = Query(default=None),
        date_from: date | None = Query(default=None),
        date_to: date | None = Query(default=None),
        recency_weight: float = Query(default=0.15, ge=0.0, le=2.0),
        search_mode: SearchMode = Query(default=SearchMode.AUTO),
        semantic_weight: float = Query(default=0.5, ge=0.0, le=1.0),
        rrf_k: int = Query(default=60, ge=1, le=200),
        limit: int = Query(default=20, ge=1, le=100),
        offset: int = Query(default=0, ge=0),
        include_full_text: bool = Query(default=False),
        retriever: AsyncLegalEvidenceRetriever = Depends(get_retriever),
    ) -> EvidenceSearchResponse:
        merged_jurisdictions = _split_csv_list(
            [*(jurisdiction or []), *(jurisdictions or [])] or None
        )
        merged_doc_types = _split_csv_list(
            [*(doc_type or []), *(doc_types or [])] or None
        )
        try:
            query = EvidenceQuery(
                q=q,
                citation=citation,
                jurisdictions=merged_jurisdictions,
                doc_types=merged_doc_types,
                date_from=date_from,
                date_to=date_to,
                recency_weight=recency_weight,
                search_mode=search_mode,
                semantic_weight=semantic_weight,
                rrf_k=rrf_k,
                limit=limit,
                offset=offset,
                include_full_text=include_full_text,
            )
        except (ValidationError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        return await retriever.search(query)

    @fastapi_app.post("/v1/evidence/pack", response_model=EvidencePack)
    async def pack_evidence_post(
        req: EvidencePackRequest,
        retriever: AsyncLegalEvidenceRetriever = Depends(get_retriever),
    ) -> EvidencePack:
        return await packer.pack_from_async_retriever(retriever, req)

    @fastapi_app.get(
        "/v1/evidence/citation/{citation:path}",
        response_model=CitationLookupResponse,
    )
    async def lookup_citation(
        citation: str,
        jurisdiction: str | None = Query(default=None),
        limit: int = Query(default=10, ge=1, le=100),
        include_full_text: bool = Query(default=False),
        retriever: AsyncLegalEvidenceRetriever = Depends(get_retriever),
    ) -> CitationLookupResponse:
        try:
            items = await retriever.lookup_by_citation(
                citation,
                jurisdiction=jurisdiction,
                limit=limit,
                include_full_text=include_full_text,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        return CitationLookupResponse(
            citation=citation,
            count=len(items),
            items=items,
        )

    @fastapi_app.get(
        "/v1/evidence/documents/{document_id}",
        response_model=EvidenceItem,
    )
    async def get_document(
        document_id: int,
        retriever: AsyncLegalEvidenceRetriever = Depends(get_retriever),
    ) -> EvidenceItem:
        if document_id < 1:
            raise HTTPException(status_code=422, detail="document_id must be >= 1")
        item = await retriever.get_document(document_id)
        if item is None:
            raise HTTPException(
                status_code=404,
                detail=f"Document {document_id} not found",
            )
        return item

    @fastapi_app.get("/v1/evidence/stats", response_model=CoverageStats)
    async def get_stats(
        retriever: AsyncLegalEvidenceRetriever = Depends(get_retriever),
    ) -> CoverageStats:
        return await retriever.get_coverage_stats()

    return fastapi_app


app = create_app()
