from __future__ import annotations

from datetime import date
from typing import Any

from law_usa.ai.analyst import (
    LegalAnalystAgent,
    assess_jurisdiction_gaps,
    build_firecrawl_query,
)
from law_usa.config import Settings
from law_usa.models import DatePrecision, DocType
from law_usa.retrieval.retriever import EvidenceItem, EvidenceQuery, EvidenceSearchResponse
from law_usa.sources.firecrawl import FirecrawlConfig, FirecrawlPersistOutcome

QUESTION = (
    "What federal statutes and New York or Texas state laws govern administrative rulemaking "
    "and agency notice?"
)


def _item(eid: int, jur: str, doc_type: DocType, subtype: str, citation: str, title: str, **kw: Any) -> EvidenceItem:
    data: dict[str, Any] = dict(
        evidence_id=eid,
        jurisdiction=jur,
        doc_type=doc_type,
        doc_subtype=subtype,
        canonical_id=f"cid-{eid}",
        citation=citation,
        title=title,
        effective_or_decision_date=date(2024, 1, 1),
        date_precision=DatePrecision.DAY,
        source_name="test",
        source_url=f"https://example.gov/{eid}",
        snippet="Agencies must publish notice of proposed rulemaking.",
        relevance_score=0.02,
        retrieval_mode="lexical",
    )
    data.update(kw)
    return EvidenceItem(**data)


FED_DOCS = [
    _item(i, "US-FED", DocType.FEDERAL_LAW, "us_code", f"5 U.S.C. § {550 + i}", f"Administrative agency notice procedure {i}")
    for i in range(1, 5)
]
TX_DOC = _item(
    201,
    "US-TX",
    DocType.STATE_LAW,
    "state_statute",
    "Tex. Gov't Code § 2001.023",
    "Notice of proposed rule by state agency; administrative procedure",
)
NY_IRRELEVANT = _item(
    301, "US-NY", DocType.STATE_LAW, "state_statute", "N.Y. Agric. & Mkts. Law § 1", "Dairy cattle inspection fees"
)


class FakeRetriever:
    _pool = None

    def __init__(self, state_docs: list[EvidenceItem], persisted: dict[int, EvidenceItem] | None = None) -> None:
        self.state_docs = state_docs
        self.persisted = persisted or {}
        self.queries: list[EvidenceQuery] = []

    async def search(self, query: EvidenceQuery) -> EvidenceSearchResponse:
        self.queries.append(query)
        jurs = set(query.jurisdictions or [])
        items: list[EvidenceItem] = []
        if "US-FED" in jurs and query.doc_types == [DocType.FEDERAL_LAW]:
            items = list(FED_DOCS)
        elif query.doc_types == [DocType.STATE_LAW]:
            items = [d for d in self.state_docs if d.jurisdiction in jurs]
        return EvidenceSearchResponse(
            items=items, count=len(items), limit=query.limit, offset=0, elapsed_ms=1.0, query=query
        )

    async def lookup_by_citation(self, citation: str, jurisdiction: str | None = None, limit: int = 10, *, include_full_text: bool = False) -> list[EvidenceItem]:
        return []

    async def get_document(self, document_id: int) -> EvidenceItem | None:
        return self.persisted.get(document_id)


class FakeFirecrawlService:
    def __init__(self, outcomes: dict[str, FirecrawlPersistOutcome] | None = None, *, active: bool = True, raise_exc: bool = False) -> None:
        self.config = FirecrawlConfig(api_key="fc-fake-key-123456789" if active else "", source="database")
        self.calls: list[tuple[str, str | None]] = []
        self.outcomes = outcomes or {}
        self.raise_exc = raise_exc

    async def search_and_persist(self, query: str, *, jurisdiction_hint: str | None = None, limit: int | None = None) -> FirecrawlPersistOutcome:
        self.calls.append((query, jurisdiction_hint))
        if self.raise_exc:
            raise RuntimeError("boom")
        return self.outcomes.get(
            jurisdiction_hint or "", FirecrawlPersistOutcome(query=query, jurisdiction_hint=jurisdiction_hint)
        )


def _settings() -> Settings:
    return Settings(llm_api_base_url="", llm_model="", llm_api_key="")


def _ny_persisted() -> EvidenceItem:
    return _item(
        900,
        "US-NY",
        DocType.STATE_LAW,
        "state_statute",
        "N.Y. A.P.A. Law § 202",
        "State Administrative Procedure Act § 202 Rule making procedures",
        source_name="firecrawl_search",
        source_url="https://www.nysenate.gov/legislation/laws/SAP/202",
        retrieval_mode="document",
        full_text="Prior to the adoption of a rule, an agency shall submit a notice of proposed rule making to the secretary of state for publication in the state register.",
    )


def test_gap_assessment_flags_missing_and_offtopic_jurisdictions() -> None:
    jurs = ["US-FED", "US-NY", "US-TX"]
    assert assess_jurisdiction_gaps([*FED_DOCS, TX_DOC], jurs, QUESTION) == ["US-NY"]
    assert assess_jurisdiction_gaps([*FED_DOCS, TX_DOC, NY_IRRELEVANT], jurs, QUESTION) == ["US-NY"]
    citation_hit = NY_IRRELEVANT.model_copy(update={"retrieval_mode": "citation"})
    assert assess_jurisdiction_gaps([*FED_DOCS, TX_DOC, citation_hit], jurs, QUESTION) == []
    strong_sem = NY_IRRELEVANT.model_copy(update={"semantic_score": 0.8})
    assert assess_jurisdiction_gaps([*FED_DOCS, TX_DOC, strong_sem], jurs, QUESTION) == []
    assert assess_jurisdiction_gaps([], ["US-FED"], QUESTION) == ["US-FED"]


def test_gap_assessment_ignores_incidental_citation_lookups() -> None:
    jurs = ["US-FED", "US-NY", "US-TX"]
    # Cross-reference lookup hit: citation mode with a high citation-similarity lexical score.
    incidental = NY_IRRELEVANT.model_copy(update={"retrieval_mode": "citation", "lexical_score": 1.4})
    assert assess_jurisdiction_gaps(
        [*FED_DOCS, TX_DOC, incidental], jurs, QUESTION, anchor_ids=set()
    ) == ["US-NY"]
    # The same hit counts when the user explicitly asked for that citation.
    assert assess_jurisdiction_gaps(
        [*FED_DOCS, TX_DOC, incidental], jurs, QUESTION, anchor_ids={incidental.evidence_id}
    ) == []


def test_firecrawl_query_stays_on_one_jurisdiction() -> None:
    topic = "federal statutes New York Texas state laws administrative rulemaking agency notice"
    tx = build_firecrawl_query("US-TX", topic)
    ny = build_firecrawl_query("US-NY", topic)
    fed = build_firecrawl_query("US-FED", topic)
    assert tx == "Texas state statute administrative rulemaking agency notice"
    assert ny == "New York state statute administrative rulemaking agency notice"
    assert "Texas" not in ny and "New York" not in tx
    assert "New York" not in fed and "Texas" not in fed
    assert "West" not in build_firecrawl_query("US-VA", "West Virginia and Virginia notice and comment")
    assert "notice and comment" in build_firecrawl_query("US-VA", "Virginia notice and comment")


async def test_state_retrieval_runs_one_branch_per_state() -> None:
    """A combined NY+TX top-N can be monopolised by one state; each state needs its own branch."""
    tx2 = TX_DOC.model_copy(
        update={"evidence_id": 202, "canonical_id": "cid-202", "citation": "Tex. Gov't Code § 2001.029"}
    )
    ny_docs = [
        NY_IRRELEVANT.model_copy(
            update={"evidence_id": 310 + i, "canonical_id": f"cid-ny-{i}", "title": f"Administrative rule making notice {i}"}
        )
        for i in range(8)
    ]

    class MonopolyRetriever(FakeRetriever):
        async def search(self, query: EvidenceQuery) -> EvidenceSearchResponse:
            resp = await super().search(query)
            if query.doc_types == [DocType.STATE_LAW]:
                # Like the real ranker: NY outranks TX, the list is cut at the limit.
                ranked = sorted(resp.items, key=lambda d: d.jurisdiction != "US-NY")[: query.limit]
                resp = resp.model_copy(update={"items": ranked, "count": len(ranked)})
            return resp

    retriever = MonopolyRetriever([*ny_docs, TX_DOC, tx2])
    agent = LegalAnalystAgent(retriever, settings=_settings(), firecrawl_service=FakeFirecrawlService())  # type: ignore[arg-type]
    brief = await agent.analyze(QUESTION, use_llm=False)
    state_queries = [q for q in retriever.queries if q.doc_types == [DocType.STATE_LAW]]
    assert sorted(tuple(q.jurisdictions or []) for q in state_queries) == [("US-NY",), ("US-TX",)]
    counts = brief.evidence_pack.jurisdiction_counts
    assert counts.get("US-TX", 0) >= 2 and counts.get("US-NY", 0) >= 2 and counts.get("US-FED", 0) >= 2


def test_firecrawl_query_builder_uses_state_names() -> None:
    q = build_firecrawl_query("US-NY", "administrative rulemaking OR agency notice")
    assert q.startswith("New York state statute")
    assert " OR " not in q
    assert build_firecrawl_query("US-FED", "rulemaking").startswith("federal statute U.S. Code")


async def test_analyst_calls_firecrawl_only_for_gap_and_packs_all_jurisdictions() -> None:
    ny_doc = _ny_persisted()
    retriever = FakeRetriever([TX_DOC, NY_IRRELEVANT], persisted={900: ny_doc})
    service = FakeFirecrawlService(
        {"US-NY": FirecrawlPersistOutcome(query="q", jurisdiction_hint="US-NY", document_ids=[900], inserted=1)}
    )
    embedded: list[list[int]] = []
    agent = LegalAnalystAgent(
        retriever,  # type: ignore[arg-type]
        settings=_settings(),
        firecrawl_service=service,  # type: ignore[arg-type]
        embed_scheduler=embedded.append,
    )
    brief = await agent.analyze(QUESTION, use_llm=False)

    assert brief.jurisdictions_analyzed == ["US-FED", "US-NY", "US-TX"]
    assert brief.evidence_gaps == ["US-NY"]
    assert [hint for _, hint in service.calls] == ["US-NY"]
    assert brief.firecrawl_used is True
    assert brief.firecrawl_added_count == 1
    assert brief.firecrawl_new_documents == 1
    assert brief.firecrawl_queries and brief.firecrawl_queries[0].startswith("New York")
    jurs = {e.jurisdiction for e in brief.evidence_pack.entries}
    assert jurs == {"US-FED", "US-NY", "US-TX"}
    fc_entries = [e for e in brief.evidence_pack.entries if e.retrieval_mode == "firecrawl"]
    assert len(fc_entries) == 1 and fc_entries[0].evidence_id == 900
    assert "notice of proposed rule making" in fc_entries[0].excerpt
    assert "Firecrawl" in brief.evidence_pack.formatted_context


async def test_analyst_skips_firecrawl_when_db_evidence_is_sufficient() -> None:
    ny_good = _item(
        302, "US-NY", DocType.STATE_LAW, "state_statute", "N.Y. A.P.A. Law § 202", "Administrative rule making notice by agency"
    )
    retriever = FakeRetriever([TX_DOC, ny_good])
    service = FakeFirecrawlService()
    agent = LegalAnalystAgent(retriever, settings=_settings(), firecrawl_service=service)  # type: ignore[arg-type]
    brief = await agent.analyze(QUESTION, use_llm=False)
    assert brief.evidence_gaps == []
    assert service.calls == []
    assert brief.firecrawl_used is False


async def test_analyst_respects_use_firecrawl_false_and_inactive_config() -> None:
    retriever = FakeRetriever([TX_DOC])
    service = FakeFirecrawlService()
    agent = LegalAnalystAgent(retriever, settings=_settings(), firecrawl_service=service)  # type: ignore[arg-type]
    brief = await agent.analyze(QUESTION, use_llm=False, use_firecrawl=False)
    assert brief.evidence_gaps == ["US-NY"]
    assert service.calls == []

    inactive = FakeFirecrawlService(active=False)
    agent2 = LegalAnalystAgent(retriever, settings=_settings(), firecrawl_service=inactive)  # type: ignore[arg-type]
    brief2 = await agent2.analyze(QUESTION, use_llm=False)
    assert inactive.calls == []
    assert brief2.firecrawl_used is False


async def test_analyst_survives_firecrawl_failures() -> None:
    retriever = FakeRetriever([TX_DOC])
    service = FakeFirecrawlService(raise_exc=True)
    agent = LegalAnalystAgent(retriever, settings=_settings(), firecrawl_service=service)  # type: ignore[arg-type]
    brief = await agent.analyze(QUESTION, use_llm=False)
    assert service.calls
    assert brief.firecrawl_added_count == 0
    assert brief.firecrawl_errors and "RuntimeError" in brief.firecrawl_errors[0]
    assert {e.jurisdiction for e in brief.evidence_pack.entries} == {"US-FED", "US-TX"}

    erroring = FakeFirecrawlService(
        {"US-NY": FirecrawlPersistOutcome(query="q", jurisdiction_hint="US-NY", errors=["Firecrawl HTTP 402 (insufficient Firecrawl credits)"])}
    )
    agent2 = LegalAnalystAgent(retriever, settings=_settings(), firecrawl_service=erroring)  # type: ignore[arg-type]
    brief2 = await agent2.analyze(QUESTION, use_llm=False)
    assert brief2.firecrawl_used is True and brief2.firecrawl_added_count == 0
    assert "402" in brief2.firecrawl_errors[0]


async def test_firecrawl_items_respect_doc_type_filter() -> None:
    ny_doc = _ny_persisted()
    retriever = FakeRetriever([], persisted={900: ny_doc})
    service = FakeFirecrawlService(
        {"US-NY": FirecrawlPersistOutcome(query="q", jurisdiction_hint="US-NY", document_ids=[900], inserted=1)}
    )
    agent = LegalAnalystAgent(retriever, settings=_settings(), firecrawl_service=service)  # type: ignore[arg-type]
    brief = await agent.analyze(QUESTION, use_llm=False, doc_types=[DocType.CASE])
    assert all(e.doc_type == DocType.CASE for e in brief.evidence_pack.entries)
