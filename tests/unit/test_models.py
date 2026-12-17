from __future__ import annotations

from datetime import date

import pytest
from pydantic import ValidationError

from law_usa.models import (
    ESTIMATED_FALLBACK_DATE,
    US_STATE_CODES,
    DatePrecision,
    DocType,
    NormalizedLegalDocument,
    RawLegalRecord,
    bound_canonical_id,
    compute_content_hash,
    extract_citations,
)


def _make_doc(**overrides) -> NormalizedLegalDocument:
    defaults = {
        "jurisdiction": "US-FED",
        "doc_type": DocType.FEDERAL_LAW,
        "doc_subtype": "us_code",
        "canonical_id": "42-usc-1983",
        "citation": "42 U.S.C. § 1983",
        "docket_number": None,
        "title": "Civil action for deprivation of rights",
        "effective_or_decision_date": date(1996, 10, 19),
        "date_precision": DatePrecision.DAY,
        "source_name": "govinfo",
        "source_url": "https://www.govinfo.gov/content/pkg/USCODE-2023-title42/html/USCODE-2023-title42.htm",
        "court_or_agency": "U.S. Congress",
        "parties": [],
        "summary": "",
        "content_text": "Every person who, under color of any statute, subjects any citizen to deprivation of rights under 42 U.S.C. § 1983 and 28 U.S.C. § 1331 shall be liable.",
    }
    defaults.update(overrides)
    return NormalizedLegalDocument(**defaults)


def test_us_state_codes_contains_all_50_states() -> None:
    assert len(US_STATE_CODES) == 50
    for code in ("AL", "CA", "NY", "TX", "WY"):
        assert code in US_STATE_CODES
    assert "DC" not in US_STATE_CODES


@pytest.mark.parametrize("jurisdiction", ["US-FED", "US-AL", "US-CA", "US-NY", "US-WY"])
def test_valid_jurisdictions_accepted(jurisdiction: str) -> None:
    doc = _make_doc(jurisdiction=jurisdiction)
    assert doc.jurisdiction == jurisdiction


@pytest.mark.parametrize("bad_jurisdiction", ["US-XX", "US-DC", "CA", "US-CALIFORNIA", "FED"])
def test_invalid_jurisdictions_rejected(bad_jurisdiction: str) -> None:
    with pytest.raises(ValidationError):
        _make_doc(jurisdiction=bad_jurisdiction)


def test_nul_bytes_and_whitespace_normalized_across_fields() -> None:
    doc = _make_doc(
        title="Civil\x00   action\t\nfor   rights",
        citation="42\x00  U.S.C.\n§   1983",
        docket_number="  24-1234\x00  (CA9)  ",
        parties=["Alice\x00   Smith", "   ", "Bob\tJones\x00"],
        content_text="Line\x00  one\t\twith   spaces.\r\n\r\n\r\n\r\nLine two\x00.",
        raw_metadata={"note": "bad\x00value", "nested": ["a\x00b"]},
    )
    assert "\x00" not in doc.title
    assert doc.title == "Civil action for rights"
    assert doc.citation == "42 U.S.C. § 1983"
    assert doc.docket_number == "24-1234 (CA9)"
    assert doc.parties == ["Alice Smith", "Bob Jones"]
    assert "\x00" not in doc.content_text
    assert doc.content_text == "Line one with spaces.\n\nLine two."
    assert doc.raw_metadata == {"note": "badvalue", "nested": ["ab"]}


def test_canonical_id_determinism_and_length_bound() -> None:
    short_id = "title-42-sec-1983"
    assert bound_canonical_id(short_id) == short_id

    long_id = "section-" + ("x" * 240)
    bounded_1 = bound_canonical_id(long_id)
    bounded_2 = bound_canonical_id(long_id)
    assert bounded_1 == bounded_2
    assert len(bounded_1) <= 256
    assert len(bounded_1) == 217

    other_long_id = "section-" + ("x" * 239) + "y"
    assert bound_canonical_id(other_long_id) != bounded_1


def test_citation_and_docket_truncation_preserves_full_originals() -> None:
    long_citation = "Cal. Code Regs. Tit. 10, § " + ("12345." * 60)
    long_docket = "No. 25-" + ("98765-" * 30)
    doc = _make_doc(citation=long_citation, docket_number=long_docket)

    assert len(doc.citation) <= 256
    assert doc.citation.endswith("...")
    assert doc.raw_metadata["full_citation"] == " ".join(long_citation.split())

    assert doc.docket_number is not None
    assert len(doc.docket_number) <= 128
    assert doc.docket_number.endswith("...")
    assert doc.raw_metadata["full_docket_number"] == " ".join(long_docket.split())


def test_content_hash_stability_and_sensitivity() -> None:
    doc1 = _make_doc()
    doc2 = _make_doc()
    assert len(doc1.content_hash) == 64
    assert doc1.content_hash == doc2.content_hash

    expected = compute_content_hash(
        jurisdiction=doc1.jurisdiction,
        doc_type=doc1.doc_type,
        canonical_id=doc1.canonical_id,
        citation=doc1.citation,
        title=doc1.title,
        effective_or_decision_date=doc1.effective_or_decision_date,
        content_text=doc1.content_text,
    )
    assert doc1.content_hash == expected

    doc3 = _make_doc(content_text="Modified statutory text.")
    assert doc3.content_hash != doc1.content_hash


def test_summary_derivation_and_citation_extraction() -> None:
    long_body = ("Section text about 17 C.F.R. § 240.10b-5 and 609 U.S. 1106. " * 25).strip()
    doc = _make_doc(summary="", content_text=long_body)
    assert 0 < len(doc.summary) <= 600
    assert doc.summary.endswith("...")

    extracted = extract_citations(
        "Under 42 U.S.C. § 1983, 17 C.F.R. § 240.10b-5, 609 U.S. 1106, "
        "985 F.3d 123, Pub. L. 117-58, and Cal. Civ. Code § 1798.100."
    )
    assert "42 U.S.C. § 1983" in extracted
    assert "17 C.F.R. § 240.10b-5" in extracted
    assert "609 U.S. 1106" in extracted
    assert "985 F.3d 123" in extracted
    assert "Pub. L. 117-58" in extracted
    assert "Cal. Civ. Code § 1798.100" in extracted


def test_from_raw_date_fallback_is_deterministic() -> None:
    raw = RawLegalRecord(
        jurisdiction="US-WY",
        doc_type=DocType.STATE_LAW,
        doc_subtype="state_regulation",
        raw_identifier="wy-reg-1",
        citation="Wyo. Code R. § 1-1",
        title="Wyoming Administrative Rule",
        effective_or_decision_date=None,
        source_name="cornell_lii",
        source_url="https://www.law.cornell.edu/regulations/wyoming/rule-1",
        content_text="Substantive regulation text for Wyoming administrative procedure.",
    )
    norm = NormalizedLegalDocument.from_raw(raw)
    assert norm.effective_or_decision_date == ESTIMATED_FALLBACK_DATE
    assert norm.date_precision == DatePrecision.ESTIMATED

    raw_with_last_mod = raw.model_copy(update={"raw_metadata": {"last_modified": "2024-07-15"}})
    norm_lm = NormalizedLegalDocument.from_raw(raw_with_last_mod)
    assert norm_lm.effective_or_decision_date == date(2024, 7, 15)
    assert norm_lm.date_precision == DatePrecision.ESTIMATED


def test_empty_required_text_rejected() -> None:
    with pytest.raises(ValidationError):
        _make_doc(content_text="   \x00\n  ")
    with pytest.raises(ValidationError):
        _make_doc(title="  \x00 ")
    with pytest.raises(ValidationError):
        _make_doc(citation="\x00")
