from __future__ import annotations

import json
import math
from datetime import date

import httpx
import pytest
import respx
from psycopg_pool import AsyncConnectionPool, ConnectionPool

from law_usa.ai.analyst import LegalAnalystAgent
from law_usa.ai.client import AsyncLawUSAClient
from law_usa.ai.mcp_server import create_mcp_server
from law_usa.ai.packer import EvidencePackRequest
from law_usa.ai.tools import LegalToolExecutor
from law_usa.api.app import create_app
from law_usa.config import Settings
from law_usa.db.repository import LegalDocumentRepository
from law_usa.embeddings.client import ExternalEmbeddingClient
from law_usa.embeddings.config_store import (
    EmbeddingConfigStore,
    EmbeddingConfigUpdate,
    EmbeddingProviderConfig,
)
from law_usa.embeddings.indexer import EmbeddingIndexer, ensure_hnsw_index_async
from law_usa.models import DatePrecision, DocType, NormalizedLegalDocument
from law_usa.retrieval.retriever import (
    AsyncLegalEvidenceRetriever,
    EvidenceQuery,
    LegalEvidenceRetriever,
    SearchMode,
    SemanticSearchUnavailableError,
)
from law_usa.scheduler import CollectionScheduler


def _deterministic_vec(text: str, dim: int = 128) -> list[float]:
    """Produce a normalized semantic-clustered vector for deterministic pgvector integration tests."""
    lower = text.lower()
    vec = [0.01] * dim
    if any(k in lower for k in ("privacy", "personal information", "data breach", "consumer")):
        for i in range(0, 32):
            vec[i] = 1.0
    if any(k in lower for k in ("civil rights", "constitutional", "1983", "due process", "deprivation")):
        for i in range(32, 64):
            vec[i] = 1.0
    if any(k in lower for k in ("securities", "fraud", "insider", "10b-5", "stock")):
        for i in range(64, 96):
            vec[i] = 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def _seed_docs(sync_pool: ConnectionPool) -> list[NormalizedLegalDocument]:
    repo = LegalDocumentRepository(sync_pool)
    docs = [
        NormalizedLegalDocument(
            jurisdiction="US-FED",
            doc_type=DocType.FEDERAL_LAW,
            doc_subtype="us_code",
            canonical_id="42-usc-1983",
            citation="42 U.S.C. § 1983",
            title="Civil action for deprivation of rights",
            effective_or_decision_date=date(2024, 6, 1),
            date_precision=DatePrecision.DAY,
            source_name="govinfo",
            source_url="https://www.govinfo.gov/app/details/USCODE-2024-title42",
            content_text=(
                "Every person who under color of any statute subjects any citizen of the United States "
                "to the deprivation of constitutional due process and civil rights shall be liable."
            ),
        ),
        NormalizedLegalDocument(
            jurisdiction="US-CA",
            doc_type=DocType.STATE_LAW,
            doc_subtype="state_statute",
            canonical_id="ca-civ-1798-100",
            citation="Cal. Civ. Code § 1798.100",
            title="California Consumer Privacy Act Notice Duties",
            effective_or_decision_date=date(2025, 3, 1),
            date_precision=DatePrecision.DAY,
            source_name="open_us_law",
            source_url="https://california.public.law/codes/ca_civ_code_section_1798.100",
            content_text=(
                "A business controlling consumer personal information must notify individuals about "
                "data collection categories and prevent unauthorized data breach disclosures."
            ),
        ),
        NormalizedLegalDocument(
            jurisdiction="US-FED",
            doc_type=DocType.CASE,
            doc_subtype="scotus_opinion",
            canonical_id="scotus-25-100",
            citation="609 U.S. 1106",
            docket_number="25-100",
            title="Anderson v. Municipal Transit Authority",
            effective_or_decision_date=date(2026, 2, 18),
            date_precision=DatePrecision.DAY,
            source_name="scotus",
            source_url="https://www.supremecourt.gov/opinions/25pdf/25-100.pdf",
            content_text=(
                "Held: A municipal transit authority is subject to federal constitutional civil rights "
                "liability under 42 U.S.C. § 1983 for unlawful due process deprivation."
            ),
        ),
        NormalizedLegalDocument(
            jurisdiction="US-FED",
            doc_type=DocType.FEDERAL_LAW,
            doc_subtype="cfr",
            canonical_id="17-cfr-240-10b-5",
            citation="17 C.F.R. § 240.10b-5",
            title="Employment of manipulative and deceptive devices",
            effective_or_decision_date=date(2025, 1, 15),
            date_precision=DatePrecision.DAY,
            source_name="ecfr",
            source_url="https://www.ecfr.gov/current/title-17/part-240/section-240.10b-5",
            content_text=(
                "Unlawful securities fraud and manipulative insider stock trading schemes in interstate commerce."
            ),
        ),
    ]
    repo.upsert_batch(docs)
    return docs


def _mock_embedding_endpoint(router: respx.MockRouter, url: str, dim: int = 128) -> None:
    def _respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        inputs = body["input"]
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": idx, "embedding": _deterministic_vec(txt, dim=dim)}
                    for idx, txt in enumerate(inputs)
                ]
            },
        )

    router.post(url).mock(side_effect=_respond)


async def test_pgvector_schema_halfvec_index_and_hybrid_search(
    sync_pool: ConnectionPool,
    async_pool: AsyncConnectionPool,
    clean_db: None,
) -> None:
    _seed_docs(sync_pool)

    # Verify pgvector extension & new tables exist
    with sync_pool.connection() as conn:
        exts = {r[0] for r in conn.execute("SELECT extname FROM pg_extension").fetchall()}
        assert "vector" in exts
        tables = {
            r[0]
            for r in conn.execute(
                "SELECT tablename FROM pg_tables WHERE schemaname = 'public'"
            ).fetchall()
        }
        assert {"legal_document_chunks", "embedding_config", "embedding_jobs"}.issubset(
            tables
        )

    # Also verify halfvec expression HNSW index creation succeeds for 3072d (> 2000d)
    async with async_pool.connection() as conn:
        async with conn.transaction():
            hv_idx = await ensure_hnsw_index_async(conn, "gemini-embedding-001", 3072)
        exists = await (
            await conn.execute(
                "SELECT indexdef FROM pg_indexes WHERE indexname = %s", (hv_idx,)
            )
        ).fetchone()
        assert exists is not None and "halfvec(3072)" in exists[0]

    # Before config: AUTO gracefully falls back to lexical; SEMANTIC raises clean error
    sync_ret = LegalEvidenceRetriever(sync_pool)
    auto_lex = sync_ret.search(EvidenceQuery(q="civil rights", search_mode=SearchMode.AUTO))
    assert auto_lex.effective_search_mode == "lexical"
    assert auto_lex.count >= 1

    with pytest.raises(SemanticSearchUnavailableError):
        sync_ret.search(EvidenceQuery(q="civil rights", search_mode=SearchMode.SEMANTIC))

    # Configure external embedding provider & backfill with mocked HTTP server
    endpoint = "https://embed.test.local/v1/embeddings"
    store = EmbeddingConfigStore()
    saved = await store.save_async(
        async_pool,
        EmbeddingConfigUpdate(
            api_base_url="https://embed.test.local/v1",
            api_key="sk-secret-key-9999",
            model_name="test-embed-128",
            dimensions=128,
        ),
    )
    assert saved.to_public().api_key_masked == "sk-s...9999"

    with respx.mock(assert_all_mocked=True) as router:
        _mock_embedding_endpoint(router, endpoint, dim=128)
        indexer = EmbeddingIndexer(config_store=store)
        report1 = await indexer.backfill_async(async_pool)
        assert report1.status == "completed"
        assert report1.docs_processed == 4
        assert report1.chunks_upserted == 4
        assert report1.embedding_dim == 128
        assert report1.hnsw_index_name is not None

        # Second backfill is idempotent -> 0 docs re-embedded
        report2 = await indexer.backfill_async(async_pool)
        assert report2.docs_processed == 0
        assert report2.chunks_upserted == 0

        # Pure semantic search (query uses synonym "insider stock" / "personal information" + filter)
        async_ret = AsyncLegalEvidenceRetriever(async_pool, config_store=store)
        sem_res = await async_ret.search(
            EvidenceQuery(
                q="unauthorized data breach of personal information",
                jurisdictions=["US-CA"],
                search_mode=SearchMode.SEMANTIC,
                limit=5,
            )
        )
        assert sem_res.effective_search_mode == "semantic"
        assert sem_res.count == 1
        assert sem_res.items[0].citation == "Cal. Civ. Code § 1798.100"
        assert sem_res.items[0].semantic_score is not None
        assert sem_res.items[0].semantic_score > 0.8

        # Hybrid RRF search fuses lexical + semantic
        hyb_res = await async_ret.search(
            EvidenceQuery(
                q="constitutional due process civil rights",
                search_mode=SearchMode.HYBRID,
                limit=5,
            )
        )
        assert hyb_res.effective_search_mode == "hybrid"
        assert hyb_res.count >= 2
        top_cites = {it.citation for it in hyb_res.items[:2]}
        assert "42 U.S.C. § 1983" in top_cites
        assert "609 U.S. 1106" in top_cites
        assert hyb_res.items[0].semantic_score is not None

        # AUTO mode now automatically uses hybrid!
        auto_hyb = await async_ret.search(
            EvidenceQuery(q="securities fraud stock", search_mode=SearchMode.AUTO)
        )
        assert auto_hyb.effective_search_mode == "hybrid"
        assert auto_hyb.items[0].citation == "17 C.F.R. § 240.10b-5"


async def test_fastapi_settings_config_pack_client_analyst_and_mcp(
    sync_pool: ConnectionPool,
    async_pool: AsyncConnectionPool,
    clean_db: None,
) -> None:
    _seed_docs(sync_pool)
    settings = Settings(admin_api_token="top-secret-admin")
    app = create_app(settings=settings, async_pool=async_pool)
    transport = httpx.ASGITransport(app=app)
    endpoint = "https://embed.test.local/v1/embeddings"

    with respx.mock(assert_all_mocked=False) as router:
        _mock_embedding_endpoint(router, endpoint, dim=128)

        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as http_client:
            # 1. Settings Web UI HTML served cleanly
            ui_resp = await http_client.get("/settings")
            assert ui_resp.status_code == 200
            assert "External Embedding Provider" in ui_resp.text

            # 2. Admin token guard blocks unauthorized PUT
            unauth = await http_client.put(
                "/v1/config/embedding",
                json={
                    "api_base_url": "https://embed.test.local/v1",
                    "api_key": "sk-api-key-5678",
                    "model_name": "test-embed-128",
                },
            )
            assert unauth.status_code == 403

            # 3. Authorized test & save via API
            headers = {"X-Admin-Token": "top-secret-admin"}
            test_resp = await http_client.post(
                "/v1/config/embedding/test",
                headers=headers,
                json={
                    "api_base_url": "https://embed.test.local/v1",
                    "api_key": "sk-api-key-5678",
                    "model_name": "test-embed-128",
                },
            )
            assert test_resp.status_code == 200
            assert test_resp.json()["ok"] is True
            assert test_resp.json()["detected_dimensions"] == 128

            save_resp = await http_client.put(
                "/v1/config/embedding",
                headers=headers,
                json={
                    "api_base_url": "https://embed.test.local/v1",
                    "api_key": "sk-api-key-5678",
                    "model_name": "test-embed-128",
                    "dimensions": 128,
                },
            )
            assert save_resp.status_code == 200
            saved_body = save_resp.json()
            assert saved_body["api_key_masked"] == "sk-a...5678"
            assert "sk-api-key-5678" not in json.dumps(saved_body)

            # 4. Synchronous backfill via API
            bf_resp = await http_client.post(
                "/v1/embeddings/backfill",
                headers=headers,
                json={"limit": 10, "wait": True},
            )
            assert bf_resp.status_code == 200
            assert bf_resp.json()["docs_processed"] == 4

            # 5. AsyncLawUSAClient SDK against FastAPI (/v1/evidence/search & /v1/evidence/pack)
            sdk = AsyncLawUSAClient(client=http_client)
            pack = await sdk.pack_evidence(
                EvidencePackRequest(
                    q="constitutional civil rights deprivation",
                    search_mode=SearchMode.HYBRID,
                    limit=5,
                )
            )
            assert pack.packed_count >= 2
            assert pack.effective_search_mode == "hybrid"
            assert "[E1]" in pack.formatted_context

            # 6. LegalToolExecutor & LegalAnalystAgent
            retriever = AsyncLegalEvidenceRetriever(async_pool, settings=settings)
            executor = LegalToolExecutor(retriever)
            tool_out = await executor.execute(
                "pack_legal_evidence",
                {"q": "consumer personal information privacy", "jurisdictions": ["US-CA"]},
            )
            assert tool_out["packed_count"] >= 1

            agent = LegalAnalystAgent(retriever, settings=settings)
            brief = await agent.analyze(
                "What laws govern constitutional civil rights deprivation?",
                jurisdictions=["US-FED", "US-CA"],
                search_mode=SearchMode.HYBRID,
            )
            assert brief.synthesis_mode == "deterministic_evidence_brief"
            assert brief.evidence_pack.packed_count >= 2
            assert "42 U.S.C. § 1983" in brief.conclusion or "609 U.S. 1106" in brief.conclusion

            # 7. MCP Server exposes all 5 legal tools
            mcp = create_mcp_server(settings=settings, async_pool=async_pool)
            tools = await mcp.list_tools()
            tool_names = {t.name for t in tools}
            assert tool_names == {
                "search_us_law",
                "lookup_legal_citation",
                "get_legal_document",
                "pack_legal_evidence",
                "get_law_coverage_stats",
            }


async def test_scheduler_advisory_lock_prevents_overlap(
    test_database_url: str,
    async_pool: AsyncConnectionPool,
    clean_db: None,
) -> None:
    settings = Settings(database_url=test_database_url)
    lock_id = 784219999

    async with async_pool.connection() as holder_conn:
        cur = await holder_conn.execute("SELECT pg_try_advisory_lock(%s)", (lock_id,))
        assert (await cur.fetchone())[0] is True  # type: ignore[index]
        try:
            scheduler = CollectionScheduler(settings, lock_id=lock_id)
            res = await scheduler.run_cycle(scope="federal", limit_per_source=1)
            assert res.skipped_locked is True
            assert res.collection_report is None
        finally:
            await holder_conn.execute("SELECT pg_advisory_unlock(%s)", (lock_id,))
