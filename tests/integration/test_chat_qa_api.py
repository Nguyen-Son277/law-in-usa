from __future__ import annotations

import json
from datetime import date

import httpx
import respx
from psycopg_pool import AsyncConnectionPool, ConnectionPool

from law_usa.api.app import create_app
from law_usa.config import Settings
from law_usa.db.repository import LegalDocumentRepository
from law_usa.models import DatePrecision, DocType, NormalizedLegalDocument


def _seed_qa_docs(sync_pool: ConnectionPool) -> None:
    repo = LegalDocumentRepository(sync_pool)
    repo.upsert_batch(
        [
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
                title="California Consumer Privacy Act General Duties",
                effective_or_decision_date=date(2025, 3, 1),
                date_precision=DatePrecision.DAY,
                source_name="open_us_law",
                source_url="https://california.public.law/codes/ca_civ_code_section_1798.100",
                content_text=(
                    "A business controlling consumer personal information must inform consumers at or "
                    "before the point of collection about the categories of personal information collected."
                ),
            ),
        ]
    )


async def test_chat_qa_ui_status_and_bilingual_analyze_endpoint(
    sync_pool: ConnectionPool,
    async_pool: AsyncConnectionPool,
    clean_db: None,
) -> None:
    _seed_qa_docs(sync_pool)
    settings = Settings(
        llm_api_base_url="https://llm.test.local/v1",
        llm_api_key="sk-super-secret-llm-key-987654",
        llm_model="test-legal-llm",
    )
    app = create_app(settings=settings, async_pool=async_pool)
    transport = httpx.ASGITransport(app=app)

    llm_calls = 0

    def _llm_handler(request: httpx.Request) -> httpx.Response:
        nonlocal llm_calls
        llm_calls += 1
        assert request.headers.get("Authorization") == "Bearer sk-super-secret-llm-key-987654"
        if llm_calls == 1:
            # Query planner response
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "english_search_query": "consumer personal information collection notice",
                                        "secondary_queries": ["California Consumer Privacy Act"],
                                        "extracted_citations": [],
                                        "inferred_jurisdictions": ["US-CA", "US-FED"],
                                        "response_language": "vi",
                                    }
                                )
                            }
                        }
                    ]
                },
            )
        # Legal synthesis response referencing [E1]
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": (
                                "## Kết luận pháp lý\n"
                                "Theo [E1] (`Cal. Civ. Code § 1798.100`), doanh nghiệp kiểm soát thông tin cá nhân "
                                "phải thông báo cho người tiêu dùng trước hoặc tại thời điểm thu thập."
                            )
                        }
                    }
                ]
            },
        )

    with respx.mock(assert_all_mocked=False) as router:
        router.post("https://llm.test.local/v1/chat/completions").mock(
            side_effect=_llm_handler
        )

        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as client:
            # 1. Chat UI HTML served at / and /ask
            for path in ("/", "/ask"):
                ui = await client.get(path)
                assert ui.status_code == 200
                assert "Kiểm chứng AI Phân tích Luật Hoa Kỳ" in ui.text

            # 2. /v1/ai/status reports configured LLM & corpus without leaking LLM_API_KEY
            st = await client.get("/v1/ai/status")
            assert st.status_code == 200
            st_json = st.json()
            assert st_json["llm_configured"] is True
            assert st_json["llm_model"] == "test-legal-llm"
            assert st_json["total_documents"] == 2
            assert "sk-super-secret-llm-key-987654" not in json.dumps(st_json)

            # 3. Full bilingual analyze call (Vietnamese question -> English retrieval -> verified Vietnamese IRAC)
            resp = await client.post(
                "/v1/ai/analyze",
                json={
                    "question": "Ở California, doanh nghiệp có nghĩa vụ thông báo gì khi thu thập thông tin cá nhân?",
                    "history": [],
                    "search_mode": "lexical",
                    "use_llm": True,
                },
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["synthesis_mode"] == "llm_synthesized"
            assert body["llm_model_used"] == "test-legal-llm"
            assert body["research_plan"]["planner_used_llm"] is True
            assert "personal information" in body["research_plan"]["english_search_query"]
            assert body["evidence_pack"]["packed_count"] >= 1
            assert any(
                e["citation"] == "Cal. Civ. Code § 1798.100"
                for e in body["evidence_pack"]["entries"]
            )
            assert body["citation_audit"]["all_verified"] is True
            assert "[E1]" in body["citation_audit"]["verified_handles"]

            # 4. Evidence-only mode (use_llm=false) skips LLM calls cleanly
            calls_before = llm_calls
            ev_only = await client.post(
                "/v1/ai/analyze",
                json={
                    "question": "deprivation of constitutional rights 42 U.S.C. § 1983",
                    "jurisdictions": ["US-FED"],
                    "use_llm": False,
                },
            )
            assert ev_only.status_code == 200
            assert llm_calls == calls_before
            assert ev_only.json()["synthesis_mode"] == "deterministic_evidence_brief"
            assert ev_only.json()["evidence_pack"]["packed_count"] >= 1
