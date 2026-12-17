from __future__ import annotations

from datetime import date

from law_usa.agents.normalizer import ValidationNormalizerAgent, parse_http_or_iso_date
from law_usa.models import ESTIMATED_FALLBACK_DATE, DatePrecision, DocType, RawLegalRecord


def _make_raw(**overrides) -> RawLegalRecord:
    base = dict(
        jurisdiction="US-CA",
        doc_type=DocType.STATE_LAW,
        doc_subtype="state_regulation",
        raw_identifier="cornell-ca-1-ccr-1",
        citation="Cal. Code Regs. Tit. 1, § 1",
        title="Cal. Code Regs. Tit. 1, § 1 - Chapter Definitions",
        effective_or_decision_date=date(2024, 5, 1),
        date_precision=DatePrecision.DAY,
        source_name="cornell_lii",
        source_url="https://www.law.cornell.edu/regulations/california/1-CCR-1",
        content_text=(
            "Pursuant to 42 U.S.C. § 1983 and 17 C.F.R. § 240.10b-5, "
            "this regulation defines key administrative rulemaking terms."
        ),
        raw_metadata={"note": "clean\x00value"},
    )
    base.update(overrides)
    return RawLegalRecord(**base)


def test_parse_http_or_iso_date() -> None:
    assert parse_http_or_iso_date("2025-07-30") == date(2025, 7, 30)
    assert parse_http_or_iso_date("2025-07-30T21:12:40Z") == date(2025, 7, 30)
    assert parse_http_or_iso_date("Wed, 30 Jul 2025 21:12:40 GMT") == date(2025, 7, 30)
    assert parse_http_or_iso_date("not-a-date") is None
    assert parse_http_or_iso_date(None) is None


def test_normalizer_rfc2822_last_modified_fallback_never_uses_today() -> None:
    agent = ValidationNormalizerAgent()
    raw = _make_raw(
        effective_or_decision_date=None,
        raw_metadata={"last_modified": "Wed, 30 Jul 2025 21:12:40 GMT"},
    )
    doc = agent.normalize_record(raw)
    assert doc.effective_or_decision_date == date(2025, 7, 30)
    assert doc.date_precision == DatePrecision.ESTIMATED


def test_normalizer_baseline_date_fallback_without_last_modified() -> None:
    agent = ValidationNormalizerAgent()
    raw = _make_raw(effective_or_decision_date=None, raw_metadata={})
    doc = agent.normalize_record(raw)
    assert doc.effective_or_decision_date == ESTIMATED_FALLBACK_DATE
    assert doc.date_precision == DatePrecision.ESTIMATED


def test_normalizer_strips_nul_extracts_citations_and_derives_summary() -> None:
    agent = ValidationNormalizerAgent()
    raw = _make_raw(
        title="Rule\x00 Title",
        content_text="See\x00 42 U.S.C. § 1983 and 609 U.S. 1106 for details. " + ("x " * 40),
        summary="",
    )
    doc = agent.normalize_record(raw)
    assert "\x00" not in doc.title
    assert "\x00" not in doc.content_text
    assert "\x00" not in doc.raw_metadata["note"]
    assert "42 U.S.C. § 1983" in doc.citations_referenced
    assert "609 U.S. 1106" in doc.citations_referenced
    assert doc.summary
    assert len(doc.summary) <= 600
    assert len(doc.content_hash) == 64


def test_normalizer_batch_isolates_invalid_records_and_deduplicates() -> None:
    agent = ValidationNormalizerAgent()
    valid_v1 = _make_raw(content_text="Original text version one for testing.")
    valid_v2 = _make_raw(content_text="Updated text version two for testing.")
    invalid_empty = _make_raw(raw_identifier="bad-empty", content_text="   \x00  ")
    invalid_jurisdiction = _make_raw(
        raw_identifier="bad-juris", jurisdiction="US-ZZ", content_text="Some text."
    )

    result = agent.normalize_batch([valid_v1, invalid_empty, valid_v2, invalid_jurisdiction])
    assert len(result.documents) == 1
    assert result.documents[0].content_text == "Updated text version two for testing."
    assert len(result.rejected) == 2
    rejected_ids = {r["raw_identifier"] for r in result.rejected}
    assert rejected_ids == {"bad-empty", "bad-juris"}
