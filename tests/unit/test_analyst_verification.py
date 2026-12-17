from __future__ import annotations

from datetime import date

import httpx
import respx

from law_usa.ai.analyst import (
    ChatMessage,
    LegalAnalystAgent,
    audit_citations,
    detect_response_language,
    infer_jurisdictions_from_text,
)
from law_usa.ai.packer import EvidencePack, PackedEvidenceEntry
from law_usa.config import Settings
from law_usa.models import DocType


def _sample_pack() -> EvidencePack:
    return EvidencePack(
        query_text="privacy",
        packed_count=2,
        total_candidates=2,
        entries=[
            PackedEvidenceEntry(
                handle="[E1]",
                authority_rank=2,
                authority_group="Federal Statutes (U.S. Code)",
                evidence_id=1,
                jurisdiction="US-FED",
                doc_type=DocType.FEDERAL_LAW,
                doc_subtype="us_code",
                canonical_id="42-usc-1983",
                citation="42 U.S.C. § 1983",
                title="Civil action for deprivation of rights",
                effective_or_decision_date=date(2024, 1, 1),
                source_url="https://www.govinfo.gov/app/details/USCODE-2024-title42",
                relevance_score=0.9,
                retrieval_mode="lexical",
                excerpt="Federal civil rights statute.",
            ),
            PackedEvidenceEntry(
                handle="[E2]",
                authority_rank=7,
                authority_group="State Statutes",
                evidence_id=2,
                jurisdiction="US-CA",
                doc_type=DocType.STATE_LAW,
                doc_subtype="state_statute",
                canonical_id="ca-civ-1798-100",
                citation="Cal. Civ. Code § 1798.100",
                title="California Consumer Privacy Act",
                effective_or_decision_date=date(2025, 1, 1),
                source_url="https://california.public.law/codes/ca_civ_code_section_1798.100",
                relevance_score=0.85,
                retrieval_mode="lexical",
                excerpt="California privacy notice duties.",
            ),
        ],
    )


def test_audit_citations_detects_verified_and_hallucinated_handles() -> None:
    pack = _sample_pack()

    clean = audit_citations(
        "Theo [E1] (42 U.S.C. § 1983) và [E2] (Cal. Civ. Code § 1798.100), doanh nghiệp phải tuân thủ [E1].",
        pack,
    )
    assert clean.all_verified is True
    assert clean.cited_handles == ["[E1]", "[E2]"]
    assert clean.verified_handles == ["[E1]", "[E2]"]
    assert clean.unverified_handles == []
    assert clean.total_available == 2

    hallucinated = audit_citations(
        "Căn cứ [E1] và phán quyết giả mạo [E9] cùng [E99].",
        pack,
    )
    assert hallucinated.all_verified is False
    assert hallucinated.verified_handles == ["[E1]"]
    assert hallucinated.unverified_handles == ["[E9]", "[E99]"]


def test_language_detection_and_state_inference() -> None:
    assert detect_response_language("Luật bảo vệ dữ liệu ở California quy định gì?") == "vi"
    assert detect_response_language("What are privacy duties in California and Texas?") == "en"
    jurs = infer_jurisdictions_from_text("Compare California and New York rules")
    assert "US-CA" in jurs
    assert "US-NY" in jurs


@respx.mock
async def test_query_planner_translates_vietnamese_and_falls_back_safely() -> None:
    endpoint = "https://llm.test.local/v1/chat/completions"
    settings = Settings(
        llm_api_base_url="https://llm.test.local/v1",
        llm_api_key="sk-llm-secret",
        llm_model="test-chat-llm",
    )

    respx.post(endpoint).mock(
        return_value=httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": (
                                "```json\n"
                                '{"english_search_query": "consumer personal information privacy notice business", '
                                '"secondary_queries": ["California Consumer Privacy Act disclosure"], '
                                '"extracted_citations": ["Cal. Civ. Code § 1798.100"], '
                                '"inferred_jurisdictions": ["CA", "US-FED"], '
                                '"response_language": "vi"}\n'
                                "```"
                            )
                        }
                    }
                ]
            },
        )
    )

    agent = LegalAnalystAgent(retriever=None, settings=settings)  # type: ignore[arg-type]
    plan = await agent._plan_research_query(
        "Ở California, doanh nghiệp có nghĩa vụ thông báo gì khi thu thập dữ liệu cá nhân?",
        history=[ChatMessage(role="user", content="Tôi muốn tìm hiểu luật quyền riêng tư")],
        explicit_jurisdictions=None,
        use_llm=True,
    )
    assert plan.planner_used_llm is True
    assert plan.response_language == "vi"
    assert "privacy" in plan.english_search_query.lower()
    assert "US-CA" in plan.inferred_jurisdictions
    assert "US-FED" in plan.inferred_jurisdictions
    assert "Cal. Civ. Code § 1798.100" in plan.extracted_citations

    # Malformed LLM JSON safely falls back without raising
    respx.post(endpoint).mock(
        return_value=httpx.Response(
            200,
            json={"choices": [{"message": {"content": "not valid json"}}]},
        )
    )
    fallback_plan = await agent._plan_research_query(
        "Luật 42 U.S.C. § 1983 ở Texas quy định gì?",
        history=None,
        explicit_jurisdictions=None,
        use_llm=True,
    )
    assert fallback_plan.planner_used_llm is False
    assert fallback_plan.response_language == "vi"
    assert "US-TX" in fallback_plan.inferred_jurisdictions
    assert "42 U.S.C. § 1983" in fallback_plan.extracted_citations
