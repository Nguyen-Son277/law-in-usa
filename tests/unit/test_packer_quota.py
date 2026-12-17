from __future__ import annotations

from datetime import date

from law_usa.ai.packer import EvidencePacker
from law_usa.models import DatePrecision, DocType
from law_usa.retrieval.retriever import EvidenceItem

_LONG = (
    "The agency shall publish general notice of proposed rule making and give interested persons "
    "an opportunity to participate through submission of written data, views, or arguments. "
) * 6


def _item(
    eid: int,
    jur: str,
    doc_type: DocType,
    subtype: str,
    citation: str,
    *,
    score: float = 0.02,
    mode: str = "hybrid",
) -> EvidenceItem:
    return EvidenceItem(
        evidence_id=eid,
        jurisdiction=jur,
        doc_type=doc_type,
        doc_subtype=subtype,
        canonical_id=f"cid-{eid}",
        citation=citation,
        title=f"Title {citation}",
        effective_or_decision_date=date(2024, 1, 1),
        date_precision=DatePrecision.DAY,
        source_name="test",
        source_url=f"https://example.gov/{eid}",
        snippet=_LONG,
        relevance_score=score,
        retrieval_mode=mode,
    )


def _corpus() -> list[EvidenceItem]:
    fed = [
        _item(i, "US-FED", DocType.FEDERAL_LAW, "us_code", f"5 U.S.C. § {550 + i}", score=0.03 - i * 0.001)
        for i in range(1, 13)
    ]
    ny = [
        _item(101, "US-NY", DocType.STATE_LAW, "state_statute", "N.Y. A.P.A. Law § 202", score=0.01),
        _item(102, "US-NY", DocType.STATE_LAW, "state_regulation", "N.Y. Comp. Codes R. & Regs. tit. 1 § 1", score=0.009),
    ]
    tx = [
        _item(201, "US-TX", DocType.STATE_LAW, "state_statute", "Tex. Gov't Code § 2001.023", score=0.011),
        _item(202, "US-TX", DocType.STATE_LAW, "state_statute", "Tex. Gov't Code § 2001.029", score=0.008),
    ]
    return [*fed, *ny, *tx]


def test_without_quota_federal_items_crowd_out_states() -> None:
    pack = EvidencePacker().pack_items(_corpus(), max_tokens=3500)
    jurs = {e.jurisdiction for e in pack.entries}
    assert jurs == {"US-FED"}  # reproduces the 12/23 all-federal packing bug
    assert pack.total_candidates == 16


def test_quota_guarantees_every_target_jurisdiction_within_budget() -> None:
    pack = EvidencePacker().pack_items(
        _corpus(),
        max_tokens=3500,
        target_jurisdictions=["US-FED", "US-NY", "US-TX"],
    )
    counts = pack.jurisdiction_counts
    assert counts.get("US-FED", 0) >= 2
    assert counts.get("US-NY", 0) >= 2
    assert counts.get("US-TX", 0) >= 2
    assert pack.estimated_tokens <= 3500 + 16
    # Handles are contiguous and ordered by authority (federal statutes before state law)
    assert [e.handle for e in pack.entries] == [f"[E{i}]" for i in range(1, len(pack.entries) + 1)]
    ranks = [e.authority_rank for e in pack.entries]
    assert ranks == sorted(ranks)


def test_quota_with_tiny_budget_prefers_one_per_jurisdiction_first() -> None:
    pack = EvidencePacker().pack_items(
        _corpus(),
        max_tokens=1100,
        target_jurisdictions=["US-FED", "US-NY", "US-TX"],
    )
    assert {e.jurisdiction for e in pack.entries} == {"US-FED", "US-NY", "US-TX"}


def test_quota_prefers_exact_citation_and_firecrawl_items() -> None:
    items = _corpus() + [
        _item(103, "US-NY", DocType.STATE_LAW, "state_statute", "N.Y. SAPA § 202 (live)", score=0.0001, mode="firecrawl"),
    ]
    pack = EvidencePacker().pack_items(
        items, max_tokens=1100, target_jurisdictions=["US-FED", "US-NY", "US-TX"]
    )
    ny_ids = [e.evidence_id for e in pack.entries if e.jurisdiction == "US-NY"]
    assert ny_ids[0] == 103


def test_single_jurisdiction_behaviour_is_unchanged() -> None:
    items = _corpus()
    base = EvidencePacker().pack_items(items, max_tokens=3500)
    single = EvidencePacker().pack_items(items, max_tokens=3500, target_jurisdictions=["US-FED"])
    assert [e.evidence_id for e in base.entries] == [e.evidence_id for e in single.entries]


def test_missing_jurisdiction_candidates_do_not_break_packing() -> None:
    fed_only = [i for i in _corpus() if i.jurisdiction == "US-FED"]
    pack = EvidencePacker().pack_items(
        fed_only, max_tokens=3500, target_jurisdictions=["US-FED", "US-NY"]
    )
    assert pack.packed_count > 0
    assert set(pack.jurisdiction_counts) == {"US-FED"}
    empty = EvidencePacker().pack_items([], target_jurisdictions=["US-FED", "US-NY"])
    assert empty.packed_count == 0
