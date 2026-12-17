from __future__ import annotations

import re
from datetime import date
from typing import Any

from pydantic import BaseModel, Field

from law_usa.models import DocType
from law_usa.retrieval.retriever import (
    AsyncLegalEvidenceRetriever,
    EvidenceItem,
    EvidenceQuery,
    LegalEvidenceRetriever,
    SearchMode,
)

_HTML_TAG_RE = re.compile(r"</?b>", re.IGNORECASE)

_AUTHORITY_MAP: dict[str, tuple[int, str]] = {
    "scotus_opinion": (1, "U.S. Supreme Court Precedent"),
    "us_code": (2, "Federal Statutes (U.S. Code)"),
    "public_law": (2, "Federal Statutes (Public Laws)"),
    "federal_court_opinion": (3, "Federal Appellate & District Court Cases"),
    "cfr": (4, "Federal Regulations (C.F.R.)"),
    "federal_register": (5, "Federal Register Rules & Executive Orders"),
    "state_constitution": (6, "State Constitutions"),
    "state_statute": (7, "State Statutes"),
    "state_regulation": (8, "State Administrative Regulations"),
}


def classify_authority(item: EvidenceItem) -> tuple[int, str]:
    """Return (priority_rank, label) reflecting US hierarchy of legal authority."""
    if item.doc_subtype in _AUTHORITY_MAP:
        return _AUTHORITY_MAP[item.doc_subtype]
    if item.doc_type == DocType.CASE:
        return (3, "Judicial Opinions & Cases")
    if item.doc_type == DocType.FEDERAL_LAW:
        return (4, "Federal Law")
    return (7, "State Law")


def _clean_excerpt(text: str, max_chars: int) -> str:
    cleaned = _HTML_TAG_RE.sub("", text or "")
    cleaned = " ".join(cleaned.split())
    if len(cleaned) <= max_chars:
        return cleaned
    cutoff = max(80, max_chars - 3)
    sliced = cleaned[:cutoff]
    ws = sliced.rfind(" ")
    if ws > cutoff // 2:
        sliced = sliced[:ws]
    return f"{sliced.rstrip()}..."


def estimate_tokens(text: str) -> int:
    """Fast heuristic token count (~4 chars/token for English legal prose)."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


class EvidencePackRequest(BaseModel):
    """Request payload for retrieving and packing LLM-ready legal evidence context."""

    q: str | None = None
    citation: str | None = None
    jurisdictions: list[str] | None = None
    doc_types: list[DocType] | None = None
    date_from: date | None = None
    date_to: date | None = None
    search_mode: SearchMode = SearchMode.AUTO
    semantic_weight: float = Field(default=0.5, ge=0.0, le=1.0)
    recency_weight: float = Field(default=0.15, ge=0.0, le=2.0)
    limit: int = Field(default=15, ge=1, le=50)
    max_tokens: int = Field(default=3000, ge=250, le=32000)
    excerpt_max_chars: int = Field(default=1200, ge=200, le=6000)


class PackedEvidenceEntry(BaseModel):
    """Single deduplicated citation-tagged evidence item packed for LLM reasoning."""

    handle: str
    authority_rank: int
    authority_group: str
    evidence_id: int
    jurisdiction: str
    doc_type: DocType
    doc_subtype: str
    canonical_id: str
    citation: str
    title: str
    effective_or_decision_date: date
    source_url: str
    relevance_score: float
    lexical_score: float | None = None
    semantic_score: float | None = None
    retrieval_mode: str
    excerpt: str


class EvidencePack(BaseModel):
    """Token-budgeted, citation-grounded evidence bundle ready for AI legal conclusions."""

    query_text: str | None = None
    effective_search_mode: str = "lexical"
    total_candidates: int = 0
    packed_count: int = 0
    estimated_tokens: int = 0
    max_tokens: int = 3000
    entries: list[PackedEvidenceEntry] = Field(default_factory=list)
    jurisdiction_counts: dict[str, int] = Field(default_factory=dict)
    formatted_context: str = ""
    elapsed_ms: float = 0.0


_PRIMARY_LAW_SUBTYPES = frozenset(
    {"us_code", "public_law", "cfr", "state_statute", "state_regulation", "state_constitution"}
)


def _authority_sort_key(it: EvidenceItem) -> tuple[int, float, int]:
    return (
        classify_authority(it)[0],
        -float(it.relevance_score),
        -it.effective_or_decision_date.toordinal(),
    )


def _coverage_quality_key(it: EvidenceItem) -> tuple[int, int, int, float]:
    """Ranking used to pick the guaranteed per-jurisdiction representatives."""
    mode_rank = 0 if it.retrieval_mode in ("citation", "firecrawl") else 1
    law_rank = 0 if it.doc_subtype in _PRIMARY_LAW_SUBTYPES else 1
    return (mode_rank, law_rank, classify_authority(it)[0], -float(it.relevance_score))


class EvidencePacker:
    """Packs legal search hits into an authority-ordered, token-budgeted LLM evidence bundle."""

    @staticmethod
    def _excerpt_for(item: EvidenceItem, excerpt_max_chars: int) -> str:
        if item.retrieval_mode == "citation" and item.full_text and item.full_text.strip():
            raw_excerpt = item.full_text
        else:
            raw_excerpt = (
                item.matched_chunk_text
                or item.snippet
                or item.summary
                or item.full_text
                or item.title
            )
        return _clean_excerpt(raw_excerpt, max_chars=excerpt_max_chars)

    @staticmethod
    def _block_for(item: EvidenceItem, handle: str, group_label: str, excerpt: str) -> str:
        return (
            f"### {handle} {item.citation} — {item.title}\n"
            f"- Authority: {group_label} | Jurisdiction: {item.jurisdiction} | "
            f"Date: {item.effective_or_decision_date.isoformat()} | Score: {item.relevance_score:.4f}\n"
            f"- Source: {item.source_url}"
            + (" (retrieved live via Firecrawl web search)" if item.retrieval_mode == "firecrawl" else "")
            + "\n"
            f"- Excerpt: {excerpt}\n"
        )

    def _select_with_jurisdiction_quota(
        self,
        deduped: list[EvidenceItem],
        ordered: list[EvidenceItem],
        *,
        target_jurisdictions: list[str],
        min_per_jurisdiction: int,
        max_tokens: int,
        base_tokens: int,
        excerpt_max_chars: int,
    ) -> list[EvidenceItem]:
        """Two-pass selection: guaranteed per-jurisdiction coverage, then authority/relevance fill."""
        cost: dict[int, int] = {}
        for it in deduped:
            excerpt = self._excerpt_for(it, excerpt_max_chars)
            cost[id(it)] = estimate_tokens(
                self._block_for(it, "[E00]", classify_authority(it)[1], excerpt)
            )

        selected: list[EvidenceItem] = []
        chosen: set[int] = set()
        running = base_tokens

        per_jur: dict[str, list[EvidenceItem]] = {}
        for jur in target_jurisdictions:
            cands = [it for it in deduped if it.jurisdiction == jur]
            cands.sort(key=_coverage_quality_key)
            per_jur[jur] = cands

        # Pass 1: round-robin so every jurisdiction gets its 1st pick before any gets a 2nd.
        for round_idx in range(min_per_jurisdiction):
            for jur in target_jurisdictions:
                cands = per_jur.get(jur) or []
                if round_idx >= len(cands):
                    continue
                it = cands[round_idx]
                if id(it) in chosen:
                    continue
                c = cost[id(it)]
                if selected and running + c > max_tokens:
                    continue
                selected.append(it)
                chosen.add(id(it))
                running += c

        # Pass 2: fill remaining budget in authority/relevance order (skip items that do not fit).
        for it in ordered:
            if id(it) in chosen:
                continue
            c = cost[id(it)]
            if selected and running + c > max_tokens:
                continue
            selected.append(it)
            chosen.add(id(it))
            running += c

        selected.sort(key=_authority_sort_key)
        return selected

    def pack_items(
        self,
        items: list[EvidenceItem],
        *,
        query_text: str | None = None,
        effective_search_mode: str = "lexical",
        max_tokens: int = 3000,
        excerpt_max_chars: int = 1200,
        elapsed_ms: float = 0.0,
        target_jurisdictions: list[str] | None = None,
        min_per_jurisdiction: int = 2,
    ) -> EvidencePack:
        # Deduplicate by (jurisdiction, doc_type, canonical_id), preserving highest relevance first
        deduped: list[EvidenceItem] = []
        seen_keys: set[tuple[str, str, str]] = set()
        for item in items:
            key = (item.jurisdiction, str(item.doc_type), item.canonical_id)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            deduped.append(item)

        # Order primarily by authority hierarchy while keeping strong relevance within each tier
        ordered = sorted(deduped, key=_authority_sort_key)

        entries: list[PackedEvidenceEntry] = []
        blocks: list[str] = []
        header_block = (
            "## Retrieved U.S. Legal & Case Evidence\n"
            "Cite supporting authorities inline using their bracketed handles (e.g., [E1], [E2]).\n"
        )
        running_tokens = estimate_tokens(header_block)

        quota_jurs: list[str] = []
        for jur in target_jurisdictions or []:
            if jur and jur not in quota_jurs:
                quota_jurs.append(jur)
        quota_mode = len(quota_jurs) >= 2 and min_per_jurisdiction > 0
        if quota_mode:
            # Selection already respects the budget; the loop below only assigns handles.
            ordered = self._select_with_jurisdiction_quota(
                deduped,
                ordered,
                target_jurisdictions=quota_jurs,
                min_per_jurisdiction=min_per_jurisdiction,
                max_tokens=max_tokens,
                base_tokens=running_tokens,
                excerpt_max_chars=excerpt_max_chars,
            )

        for item in ordered:
            rank, group_label = classify_authority(item)
            excerpt = self._excerpt_for(item, excerpt_max_chars)
            handle = f"[E{len(entries) + 1}]"
            block = self._block_for(item, handle, group_label, excerpt)
            block_tokens = estimate_tokens(block)
            if entries and (running_tokens + block_tokens) > max_tokens:
                if quota_mode:
                    # Handle-length drift ([E9] -> [E10]) can add a token; never drop coverage.
                    if (running_tokens + block_tokens) > max_tokens + 8:
                        continue
                else:
                    break

            entries.append(
                PackedEvidenceEntry(
                    handle=handle,
                    authority_rank=rank,
                    authority_group=group_label,
                    evidence_id=item.evidence_id,
                    jurisdiction=item.jurisdiction,
                    doc_type=item.doc_type,
                    doc_subtype=item.doc_subtype,
                    canonical_id=item.canonical_id,
                    citation=item.citation,
                    title=item.title,
                    effective_or_decision_date=item.effective_or_decision_date,
                    source_url=item.source_url,
                    relevance_score=item.relevance_score,
                    lexical_score=item.lexical_score,
                    semantic_score=item.semantic_score,
                    retrieval_mode=item.retrieval_mode,
                    excerpt=excerpt,
                )
            )
            blocks.append(block)
            running_tokens += block_tokens

        formatted = (
            f"{header_block}\n" + "\n".join(blocks)
            if blocks
            else "No matching U.S. legal or case authorities were retrieved for this query."
        )
        jurisdiction_counts: dict[str, int] = {}
        for entry in entries:
            jurisdiction_counts[entry.jurisdiction] = (
                jurisdiction_counts.get(entry.jurisdiction, 0) + 1
            )
        return EvidencePack(
            jurisdiction_counts=jurisdiction_counts,
            query_text=query_text,
            effective_search_mode=effective_search_mode,
            total_candidates=len(deduped),
            packed_count=len(entries),
            estimated_tokens=estimate_tokens(formatted),
            max_tokens=max_tokens,
            entries=entries,
            formatted_context=formatted,
            elapsed_ms=round(elapsed_ms, 3),
        )

    async def pack_from_async_retriever(
        self,
        retriever: AsyncLegalEvidenceRetriever,
        request: EvidencePackRequest,
    ) -> EvidencePack:
        query = EvidenceQuery(
            q=request.q,
            citation=request.citation,
            jurisdictions=request.jurisdictions,
            doc_types=request.doc_types,
            date_from=request.date_from,
            date_to=request.date_to,
            search_mode=request.search_mode,
            semantic_weight=request.semantic_weight,
            recency_weight=request.recency_weight,
            limit=request.limit,
            include_full_text=False,
        )
        response = await retriever.search(query)
        return self.pack_items(
            response.items,
            query_text=request.q or request.citation,
            effective_search_mode=response.effective_search_mode,
            max_tokens=request.max_tokens,
            excerpt_max_chars=request.excerpt_max_chars,
            elapsed_ms=response.elapsed_ms,
        )

    def pack_from_sync_retriever(
        self,
        retriever: LegalEvidenceRetriever,
        request: EvidencePackRequest,
    ) -> EvidencePack:
        query = EvidenceQuery(
            q=request.q,
            citation=request.citation,
            jurisdictions=request.jurisdictions,
            doc_types=request.doc_types,
            date_from=request.date_from,
            date_to=request.date_to,
            search_mode=request.search_mode,
            semantic_weight=request.semantic_weight,
            recency_weight=request.recency_weight,
            limit=request.limit,
            include_full_text=False,
        )
        response = retriever.search(query)
        return self.pack_items(
            response.items,
            query_text=request.q or request.citation,
            effective_search_mode=response.effective_search_mode,
            max_tokens=request.max_tokens,
            excerpt_max_chars=request.excerpt_max_chars,
            elapsed_ms=response.elapsed_ms,
        )
