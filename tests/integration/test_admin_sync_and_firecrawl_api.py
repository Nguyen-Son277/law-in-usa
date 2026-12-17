from __future__ import annotations

import gzip
import json
import math
from datetime import date
from typing import Any

import httpx
import respx
from psycopg_pool import AsyncConnectionPool, ConnectionPool

from law_usa.api.app import create_app
from law_usa.config import Settings
from law_usa.db.repository import LegalDocumentRepository
from law_usa.db.sync import CorpusSyncPusher, SyncPushError, row_to_import_item
from law_usa.embeddings.config_store import EmbeddingConfigStore, EmbeddingConfigUpdate
from law_usa.embeddings.indexer import EmbeddingIndexer
from law_usa.models import DatePrecision, DocType, NormalizedLegalDocument
from law_usa.sources.firecrawl import clear_firecrawl_cache

ADMIN = "unit-admin-token-7f3a"
FC_KEY = "fc-integration-secret-abcdef123456"
QUESTION = (
    "What federal statutes and New York or Texas state laws govern administrative rulemaking "
    "and agency notice?"
)


def _settings(**kw: Any) -> Settings:
    base: dict[str, Any] = dict(
        admin_api_token=ADMIN,
        llm_api_base_url="",
        llm_model="",
        llm_api_key="",
        embedding_api_base_url="",
        embedding_model="",
        embedding_api_key="",
    )
    base.update(kw)
    return Settings(**base)


def _doc(i: int, jur: str, doc_type: DocType, subtype: str, citation: str, title: str, text: str) -> NormalizedLegalDocument:
    return NormalizedLegalDocument(
        jurisdiction=jur,
        doc_type=doc_type,
        doc_subtype=subtype,
        canonical_id=f"doc-{i}",
        citation=citation,
        title=title,
        effective_or_decision_date=date(2024, 1, 1 + (i % 27)),
        date_precision=DatePrecision.DAY,
        source_name="test_source",
        source_url=f"https://example.gov/doc/{i}",
        content_text=text,
    )


def _payload(items: list[dict[str, Any]], *, run_analyze: bool = False) -> bytes:
    return gzip.compress(json.dumps({"items": items, "run_analyze": run_analyze}).encode())


def _items(n: int) -> list[dict[str, Any]]:
    return [
        json.loads(
            _doc(i, "US-NY", DocType.STATE_LAW, "state_statute", f"N.Y. Exec. Law § {i}", f"Section {i}", f"Body text {i} " * 20).model_dump_json()
        )
        for i in range(n)
    ]


async def test_admin_import_requires_token_supports_gzip_and_is_idempotent(
    sync_pool: ConnectionPool, async_pool: AsyncConnectionPool, clean_db: None
) -> None:
    app = create_app(settings=_settings(), async_pool=async_pool)
    transport = httpx.ASGITransport(app=app)
    items = _items(5)
    items[0]["content_hash"] = "a" * 64  # explicit source hash must be preserved verbatim
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        url = "/v1/admin/documents/import"
        hdr = {"Content-Encoding": "gzip", "Content-Type": "application/json"}
        r = await client.post(url, content=_payload(items), headers=hdr)
        assert r.status_code == 403
        r = await client.post(url, content=_payload(items), headers={**hdr, "X-Admin-Token": "wrong"})
        assert r.status_code == 403

        ok_hdr = {**hdr, "X-Admin-Token": ADMIN}
        r = await client.post(url, content=_payload(items), headers=ok_hdr)
        assert r.status_code == 200, r.text
        body = r.json()
        assert (body["received"], body["inserted"], body["updated"], body["unchanged"]) == (5, 5, 0, 0)

        r = await client.post(url, content=_payload(items, run_analyze=True), headers=ok_hdr)
        body = r.json()
        assert (body["inserted"], body["unchanged"], body["analyzed"], body["total_documents"]) == (0, 5, True, 5)

        # Plain JSON (no gzip) also accepted; invalid rows are rejected individually
        bad = dict(items[1], jurisdiction="US-ZZ", canonical_id="bad-1")
        r = await client.post(
            url,
            content=json.dumps({"items": [bad, items[2]]}).encode(),
            headers={"Content-Type": "application/json", "X-Admin-Token": ADMIN},
        )
        body = r.json()
        assert body["rejected"] == 1 and body["unchanged"] == 1
        assert "bad-1" in body["errors"][0]

        r = await client.post(url, content=b"\x1f\x8bnot-gzip", headers=ok_hdr)
        assert r.status_code == 400
        r = await client.post(url, content=_payload(_items(501)), headers=ok_hdr)
        assert r.status_code == 413
        r = await client.post(url, content=gzip.compress(b"[]"), headers=ok_hdr)
        assert r.status_code == 422

    # A secondary token is accepted alongside the primary one (additive, rotatable sync token)
    app2 = create_app(settings=_settings(admin_api_token_secondary="sync-only-token-42"), async_pool=async_pool)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app2), base_url="http://testserver") as client2:
        hdr2 = {"Content-Encoding": "gzip", "Content-Type": "application/json"}
        r = await client2.post(url, content=_payload([]), headers={**hdr2, "X-Admin-Token": "sync-only-token-42"})
        assert r.status_code == 200
        r = await client2.post(url, content=_payload([]), headers={**hdr2, "X-Admin-Token": ADMIN})
        assert r.status_code == 200
        r = await client2.post(url, content=_payload([]), headers={**hdr2, "X-Admin-Token": "sync-only-token-4"})
        assert r.status_code == 403

    with sync_pool.connection() as conn:
        row = conn.execute(
            "SELECT content_hash FROM legal_documents WHERE canonical_id = %s", (items[0]["canonical_id"],)
        ).fetchone()
    assert row is not None and row[0] == "a" * 64


async def test_firecrawl_config_api_masks_key_and_status_reports_it(
    async_pool: AsyncConnectionPool, clean_db: None
) -> None:
    clear_firecrawl_cache()
    app = create_app(settings=_settings(), async_pool=async_pool)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        r = await client.get("/v1/config/firecrawl")
        assert r.status_code == 200
        assert r.json()["is_active"] is False

        r = await client.put("/v1/config/firecrawl", json={"api_key": FC_KEY})
        assert r.status_code == 403

        admin = {"X-Admin-Token": ADMIN}
        r = await client.put(
            "/v1/config/firecrawl",
            json={"api_key": FC_KEY, "api_base_url": "https://api.firecrawl.dev", "allowed_domains": "*.gov, law.cornell.edu", "max_results": 2},
            headers=admin,
        )
        assert r.status_code == 200, r.text
        assert FC_KEY not in r.text
        data = r.json()
        assert data["is_active"] and data["has_api_key"] and data["allowed_domains"] == ["gov", "law.cornell.edu"]

        # Omitting api_key keeps the stored key; enabled=false deactivates
        r = await client.put("/v1/config/firecrawl", json={"enabled": False}, headers=admin)
        assert r.json()["has_api_key"] is True and r.json()["is_active"] is False
        r = await client.put("/v1/config/firecrawl", json={"enabled": True, "max_results": 2}, headers=admin)
        assert r.json()["is_active"] is True

        r = await client.get("/v1/config/firecrawl")
        assert FC_KEY not in r.text
        status = (await client.get("/v1/ai/status")).json()
        assert status["firecrawl_configured"] is True and status["firecrawl_enabled"] is True

        with respx.mock(assert_all_mocked=False) as router:
            route = router.post("https://api.firecrawl.dev/v2/search").mock(
                return_value=httpx.Response(
                    200,
                    json={"success": True, "data": {"web": [{"url": "https://www.law.cornell.edu/uscode/text/5/553"}, {"url": "https://blog.example.com/x"}]}},
                )
            )
            r = await client.post("/v1/config/firecrawl/test", headers=admin)
            assert r.status_code == 200
            res = r.json()
            assert res["ok"] is True and res["total_results"] == 2 and res["accepted_results"] == 1
            sent = json.loads(route.calls[0].request.content)
            assert "scrapeOptions" not in sent  # connection test never spends scrape credits
            assert route.calls[0].request.headers["Authorization"] == f"Bearer {FC_KEY}"

        r = await client.post("/v1/config/firecrawl/test", json={"api_key": ""}, headers=admin)
        assert r.json()["ok"] is False


async def test_analyze_endpoint_fills_state_gap_via_firecrawl_and_persists(
    sync_pool: ConnectionPool, async_pool: AsyncConnectionPool, clean_db: None
) -> None:
    clear_firecrawl_cache()
    LegalDocumentRepository(sync_pool).upsert_batch(
        [
            _doc(1, "US-FED", DocType.FEDERAL_LAW, "us_code", "5 U.S.C. § 551", "Administrative procedure definitions agency rule", "Administrative rulemaking: each agency shall publish notice of proposed rulemaking."),
            _doc(2, "US-TX", DocType.STATE_LAW, "state_statute", "Tex. Gov't Code § 2001.023", "Notice of proposed rule agency administrative", "A state agency engaged in administrative rulemaking shall give notice of a proposed rule."),
        ]
    )
    app = create_app(
        settings=_settings(llm_api_base_url="https://llm.test.local/v1", llm_model="test-llm", llm_api_key="sk-llm"),
        async_pool=async_pool,
    )
    transport = httpx.ASGITransport(app=app)

    def _llm(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if "query planner" in body["messages"][0]["content"]:
            content = json.dumps(
                {
                    "english_search_query": "administrative rulemaking agency notice",
                    "secondary_queries": [],
                    "extracted_citations": [],
                    "suggested_citations": [],
                    "inferred_jurisdictions": ["US-FED", "US-NY", "US-TX"],
                    "response_language": "en",
                }
            )
        else:
            content = "Federal [E1]; New York and Texas authorities are listed in the evidence."
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})
    ny_md = (
        "# New York State Administrative Procedure Act § 202 Rule making procedures\n"
        + "Prior to the adoption of a rule, an agency shall submit a notice of proposed rule making "
        "to the secretary of state for publication in the state register. " * 5
    )

    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        r = await client.put("/v1/config/firecrawl", json={"api_key": FC_KEY}, headers={"X-Admin-Token": ADMIN})
        assert r.status_code == 200
        with respx.mock(assert_all_mocked=False) as router:
            router.post("https://llm.test.local/v1/chat/completions").mock(side_effect=_llm)
            route = router.post("https://api.firecrawl.dev/v2/search").mock(
                return_value=httpx.Response(
                    200,
                    json={
                        "success": True,
                        "data": {
                            "web": [
                                {"url": "https://www.nysenate.gov/legislation/laws/SAP/202", "title": "NY State Administrative Procedure Act Section 202", "markdown": ny_md},
                                {"url": "https://www.lawfirm-blog.com/ny-sapa", "title": "blog", "markdown": ny_md},
                            ]
                        },
                    },
                )
            )
            r = await client.post("/v1/ai/analyze", json={"question": QUESTION})
            assert r.status_code == 200, r.text
            brief = r.json()
            assert brief["evidence_gaps"] == ["US-NY"]
            assert brief["firecrawl_used"] is True
            assert brief["firecrawl_new_documents"] == 1
            jurs = {e["jurisdiction"] for e in brief["evidence_pack"]["entries"]}
            assert {"US-FED", "US-NY", "US-TX"} <= jurs
            fc = [e for e in brief["evidence_pack"]["entries"] if e["retrieval_mode"] == "firecrawl"]
            assert fc and fc[0]["source_url"] == "https://www.nysenate.gov/legislation/laws/SAP/202"
            assert route.call_count == 1
            sent = json.loads(route.calls[0].request.content)
            assert sent["query"].startswith("New York")
            assert sent["scrapeOptions"]["formats"] == ["markdown"]

            # Same question again: served from cache, no new Firecrawl credit spent
            r2 = await client.post("/v1/ai/analyze", json={"question": QUESTION})
            assert r2.status_code == 200
            assert route.call_count == 1

            # use_firecrawl=false never calls Firecrawl
            clear_firecrawl_cache()
            r3 = await client.post("/v1/ai/analyze", json={"question": QUESTION, "use_firecrawl": False})
            assert r3.json()["firecrawl_used"] is False
            assert route.call_count == 1

    with sync_pool.connection() as conn:
        rows = conn.execute(
            "SELECT jurisdiction, doc_type, source_name, source_url FROM legal_documents WHERE source_name = 'firecrawl_search'"
        ).fetchall()
    assert rows == [("US-NY", "state_law", "firecrawl_search", "https://www.nysenate.gov/legislation/laws/SAP/202")]


def test_sync_pusher_streams_gzip_batches_with_retry_and_final_analyze(
    sync_pool: ConnectionPool, test_database_url: str, clean_db: None
) -> None:
    LegalDocumentRepository(sync_pool).upsert_batch(
        [_doc(i, "US-CA", DocType.STATE_LAW, "state_statute", f"Cal. Gov. Code § {i}", f"Sec {i}", f"Text {i} " * 30) for i in range(7)]
    )
    received: list[dict[str, Any]] = []
    calls = {"n": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        assert request.headers["X-Admin-Token"] == ADMIN
        assert request.headers["Content-Encoding"] == "gzip"
        if calls["n"] == 2:
            return httpx.Response(502, text="bad gateway")  # transient tunnel error -> retried
        payload = json.loads(gzip.decompress(request.content))
        received.append(payload)
        n = len(payload["items"])
        return httpx.Response(200, json={"inserted": n, "updated": 0, "unchanged": 0, "rejected": 0, "total_documents": 7 if payload["run_analyze"] else None})

    sleeps: list[float] = []
    pusher = CorpusSyncPusher(
        test_database_url,
        "https://remote.example",
        ADMIN,
        batch_size=3,
        http_client=httpx.Client(transport=httpx.MockTransport(_handler)),
        sleep=sleeps.append,
    )
    assert pusher.count_pending() == 7
    report = pusher.push()
    assert report.sent == 7 and report.inserted == 7 and report.batches == 3
    assert [len(p["items"]) for p in received] == [3, 3, 1, 0]
    assert received[-1]["run_analyze"] is True and report.remote_total_documents == 7
    assert sleeps == [2.0]
    first = received[0]["items"][0]
    assert first["content_hash"] and len(first["content_hash"]) == 64
    NormalizedLegalDocument.model_validate(first)

    # Resume from last id sends nothing new
    resumed = pusher.push(start_id=report.last_id)
    assert resumed.sent == 0

    # Hard 403 stops immediately without retries
    deny = CorpusSyncPusher(
        test_database_url,
        "https://remote.example",
        "bad",
        http_client=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(403, text="nope"))),
        sleep=sleeps.append,
    )
    try:
        deny.push()
        raise AssertionError("expected SyncPushError")
    except SyncPushError as exc:
        assert "403" in str(exc)

    # Size-based splitting keeps large batches under the request budget
    tiny = CorpusSyncPusher(
        test_database_url,
        "https://remote.example",
        ADMIN,
        batch_size=7,
        max_request_bytes=1,
        http_client=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"inserted": len(json.loads(gzip.decompress(r.content))["items"])}))),
    )
    split = tiny.push()
    assert split.sent == 7 and split.batches == 7
    with sync_pool.connection() as conn:
        row = conn.execute("SELECT * FROM legal_documents ORDER BY id LIMIT 1").fetchone()
    assert row is not None


def _vec(text: str, dim: int = 64) -> list[float]:
    vec = [((hash(text) >> i) & 7) / 7.0 + 0.01 for i in range(dim)]
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec]


async def test_priority_backfill_order_resilience_and_auto_embed(
    sync_pool: ConnectionPool, async_pool: AsyncConnectionPool, clean_db: None
) -> None:
    LegalDocumentRepository(sync_pool).upsert_batch(
        [
            _doc(1, "US-CA", DocType.STATE_LAW, "state_statute", "Cal. Gov. Code § 1", "State one", "state law text one " * 10),
            _doc(2, "US-FED", DocType.CASE, "scotus_opinion", "600 U.S. 1", "Case two", "case text two " * 10),
            _doc(3, "US-FED", DocType.FEDERAL_LAW, "us_code", "5 U.S.C. § 553", "Rule making", "federal text three " * 10),
            _doc(4, "US-TX", DocType.STATE_LAW, "state_statute", "Tex. Gov't Code § 1", "POISON state four", "POISON text four " * 10),
            _doc(5, "US-NY", DocType.STATE_LAW, "state_statute", "N.Y. Exec. Law § 5", "State five", "state law text five " * 10),
        ]
    )
    endpoint = "https://embed.test.local/v1/embeddings"
    store = EmbeddingConfigStore(_settings())
    await store.save_async(
        async_pool,
        EmbeddingConfigUpdate(api_base_url="https://embed.test.local/v1", api_key="sk-x", model_name="test-embed", dimensions=64),
    )

    def _respond(request: httpx.Request) -> httpx.Response:
        inputs = json.loads(request.content)["input"]
        if any("POISON" in t for t in inputs):
            return httpx.Response(400, json={"error": "bad input"})
        return httpx.Response(200, json={"data": [{"index": i, "embedding": _vec(t)} for i, t in enumerate(inputs)]})

    async def _no_sleep(_: float) -> None:
        return None

    def _embedded_canonicals() -> list[str]:
        with sync_pool.connection() as conn:
            rows = conn.execute(
                "SELECT DISTINCT d.canonical_id FROM legal_document_chunks c JOIN legal_documents d ON d.id = c.document_id ORDER BY 1"
            ).fetchall()
        return [r[0] for r in rows]

    with respx.mock(assert_all_mocked=True) as router:
        router.post(endpoint).mock(side_effect=_respond)
        indexer = EmbeddingIndexer(_settings(), config_store=store)

        r1 = await indexer.backfill_async(async_pool, limit=1, doc_batch_size=1, priority_order=True)
        assert _embedded_canonicals() == ["doc-3"]  # federal_law first
        r2 = await indexer.backfill_async(async_pool, limit=1, doc_batch_size=1, priority_order=True)
        assert _embedded_canonicals() == ["doc-2", "doc-3"]  # then case
        assert r1.status == r2.status == "completed"

        from law_usa.embeddings.indexer import BackfillProgress

        progress = BackfillProgress()
        report = await indexer.backfill_async(
            async_pool,
            doc_batch_size=8,
            priority_order=True,
            resilient=True,
            concurrency=2,
            progress=progress,
            sleep=_no_sleep,
        )
        assert report.status == "partial"  # poison doc skipped, recorded as error
        assert report.docs_processed == 2
        assert _embedded_canonicals() == ["doc-1", "doc-2", "doc-3", "doc-5"]
        assert progress.status == "partial" and progress.skipped_documents == 1 and progress.batches_failed >= 2

        # Strict mode still raises on provider errors (CLI/API wait=True behaviour)
        try:
            await indexer.backfill_async(async_pool, doc_batch_size=8)
            raise AssertionError("expected failure")
        except Exception as exc:
            assert "400" in str(exc)

        # Post-fetch auto-embed only touches the requested ids
        LegalDocumentRepository(sync_pool).upsert_batch(
            [_doc(6, "US-NY", DocType.STATE_LAW, "state_statute", "N.Y. SAPA § 202", "Fetched", "fetched text six " * 10)]
        )
        with sync_pool.connection() as conn:
            new_id = conn.execute("SELECT id FROM legal_documents WHERE canonical_id = 'doc-6'").fetchone()[0]
        auto = await indexer.embed_document_ids_async(async_pool, [new_id])
        assert auto is not None and auto.docs_processed == 1
        assert "doc-6" in _embedded_canonicals()
        assert await indexer.embed_document_ids_async(async_pool, []) is None

    with sync_pool.connection() as conn:
        jobs = conn.execute("SELECT status, docs_processed FROM embedding_jobs ORDER BY started_at").fetchall()
    # auto-embed does not create job rows; the strict failure is recorded as failed
    assert [j[0] for j in jobs] == ["completed", "completed", "partial", "failed"]


async def test_resilient_backfill_does_not_skip_documents_during_provider_outage(
    sync_pool: ConnectionPool, async_pool: AsyncConnectionPool, clean_db: None
) -> None:
    """429/5xx hit every document; they must trigger back-off, not poison-document skipping."""
    LegalDocumentRepository(sync_pool).upsert_batch(
        [
            _doc(i, "US-CA", DocType.STATE_LAW, "state_statute", f"Cal. Gov. Code § {i}", f"State {i}", f"state law text {i} " * 10)
            for i in range(1, 5)
        ]
    )
    endpoint = "https://embed.test.local/v1/embeddings"
    store = EmbeddingConfigStore(_settings())
    await store.save_async(
        async_pool,
        EmbeddingConfigUpdate(api_base_url="https://embed.test.local/v1", api_key="sk-x", model_name="test-embed", dimensions=64),
    )
    calls = {"n": 0}

    def _respond(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] <= 30:  # long outage: more than one isolation pass worth of failures
            return httpx.Response(503, json={"error": "upstream unavailable"})
        inputs = json.loads(request.content)["input"]
        return httpx.Response(200, json={"data": [{"index": i, "embedding": _vec(t)} for i, t in enumerate(inputs)]})

    async def _no_sleep(_: float) -> None:
        return None

    from law_usa.embeddings.client import ExternalEmbeddingClient
    from law_usa.embeddings.indexer import BackfillProgress

    cfg = await store.get_async(async_pool)
    with respx.mock(assert_all_mocked=True) as router:
        router.post(endpoint).mock(side_effect=_respond)
        client = ExternalEmbeddingClient(cfg, max_retries=0)
        indexer = EmbeddingIndexer(_settings(), config_store=store, client=client)
        progress = BackfillProgress()
        report = await indexer.backfill_async(
            async_pool,
            doc_batch_size=4,
            resilient=True,
            max_consecutive_failures=60,
            progress=progress,
            sleep=_no_sleep,
        )
    assert report.docs_processed == 4
    assert progress.skipped_documents == 0
    assert progress.batches_failed >= 2


def test_row_to_import_item_roundtrip_shape() -> None:
    row = (
        1, "US-FED", "federal_law", "us_code", "uscode-5-sec-553", "5 U.S.C. § 553", None, "Rule making",
        date(2024, 1, 1), "day", "govinfo", "https://www.govinfo.gov/x", None, [], "", "Body text", [], {}, "b" * 64,
    )
    item = row_to_import_item(row)
    doc = NormalizedLegalDocument.model_validate(item)
    assert doc.content_hash == "b" * 64
    assert item["effective_or_decision_date"] == "2024-01-01"
