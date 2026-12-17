from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from psycopg_pool import AsyncConnectionPool

from law_usa.ai.tools import LegalToolExecutor
from law_usa.config import Settings, get_settings
from law_usa.db.pool import create_async_pool
from law_usa.retrieval.retriever import AsyncLegalEvidenceRetriever

try:
    from mcp.server.mcpserver import MCPServer as _BaseMCPServer
except ImportError:  # pragma: no cover - fallback for mcp 1.x
    from mcp.server.fastmcp import FastMCP as _BaseMCPServer  # type: ignore[assignment]


def create_mcp_server(
    settings: Settings | None = None,
    *,
    async_pool: AsyncConnectionPool | None = None,
) -> Any:
    """Create a configured MCP server exposing U.S. legal & case retrieval tools."""
    resolved = settings or get_settings()
    state: dict[str, Any] = {"pool": async_pool, "owns_pool": async_pool is None}

    async def _get_executor() -> LegalToolExecutor:
        pool: AsyncConnectionPool | None = state["pool"]
        if pool is None:
            pool = create_async_pool(
                resolved.database_url,
                min_size=resolved.db_pool_min_size,
                max_size=resolved.db_pool_max_size,
            )
            await pool.open()
            state["pool"] = pool
        retriever = AsyncLegalEvidenceRetriever(pool, settings=resolved)
        return LegalToolExecutor(retriever)

    @asynccontextmanager
    async def lifespan(_server: Any) -> AsyncIterator[None]:
        try:
            yield
        finally:
            if state["owns_pool"] and state["pool"] is not None:
                await state["pool"].close()
                state["pool"] = None

    mcp = _BaseMCPServer(
        name="law-in-usa",
        instructions=(
            "Query U.S. federal laws, all 50 state statutes/constitutions/regulations, "
            "and recent Supreme Court & federal court opinions stored in PostgreSQL with pgvector."
        ),
        lifespan=lifespan,
    )

    @mcp.tool()
    async def search_us_law(
        q: str | None = None,
        citation: str | None = None,
        jurisdictions: list[str] | None = None,
        doc_types: list[str] | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        search_mode: str = "auto",
        limit: int = 10,
    ) -> str:
        """Search U.S. federal laws, 50-state laws, and recent court cases (hybrid lexical + pgvector)."""
        executor = await _get_executor()
        result = await executor.execute(
            "search_us_law",
            {
                "q": q,
                "citation": citation,
                "jurisdictions": jurisdictions,
                "doc_types": doc_types,
                "date_from": date_from,
                "date_to": date_to,
                "search_mode": search_mode,
                "limit": limit,
            },
        )
        return json.dumps(result, indent=2)

    @mcp.tool()
    async def lookup_legal_citation(
        citation: str,
        jurisdiction: str | None = None,
        limit: int = 10,
        include_full_text: bool = False,
    ) -> str:
        """Look up an exact or fuzzy U.S. legal citation or docket number."""
        executor = await _get_executor()
        result = await executor.execute(
            "lookup_legal_citation",
            {
                "citation": citation,
                "jurisdiction": jurisdiction,
                "limit": limit,
                "include_full_text": include_full_text,
            },
        )
        return json.dumps(result, indent=2)

    @mcp.tool()
    async def get_legal_document(document_id: int) -> str:
        """Fetch full text and provenance metadata for a specific evidence_id."""
        executor = await _get_executor()
        result = await executor.execute(
            "get_legal_document", {"document_id": document_id}
        )
        return json.dumps(result, indent=2)

    @mcp.tool()
    async def pack_legal_evidence(
        q: str,
        jurisdictions: list[str] | None = None,
        doc_types: list[str] | None = None,
        search_mode: str = "auto",
        limit: int = 15,
        max_tokens: int = 3000,
    ) -> str:
        """Retrieve, authority-rank, and pack citation-tagged [E1]/[E2] legal evidence within a token budget."""
        executor = await _get_executor()
        result = await executor.execute(
            "pack_legal_evidence",
            {
                "q": q,
                "jurisdictions": jurisdictions,
                "doc_types": doc_types,
                "search_mode": search_mode,
                "limit": limit,
                "max_tokens": max_tokens,
            },
        )
        return json.dumps(result, indent=2)

    @mcp.tool()
    async def get_law_coverage_stats() -> str:
        """Return corpus statistics across US-FED, all 50 US states, and recent cases."""
        executor = await _get_executor()
        result = await executor.execute("get_law_coverage_stats", {})
        return json.dumps(result, indent=2)

    return mcp


def run_mcp_stdio_server(settings: Settings | None = None) -> None:
    """Run the law-in-usa MCP server over standard I/O."""
    server = create_mcp_server(settings)
    server.run(transport="stdio")
