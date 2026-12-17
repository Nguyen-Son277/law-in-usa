from __future__ import annotations

import logging
import time
from datetime import date, datetime
from enum import StrEnum
from typing import Any

import psycopg.errors
from psycopg_pool import AsyncConnectionPool, ConnectionPool
from pydantic import BaseModel, Field, field_validator, model_validator

from law_usa.config import Settings, get_settings
from law_usa.embeddings.client import ExternalEmbeddingClient, ExternalEmbeddingError
from law_usa.embeddings.config_store import EmbeddingConfigStore, EmbeddingProviderConfig
from law_usa.embeddings.indexer import format_pgvector_literal, vector_cast_type
from law_usa.models import (
    US_STATE_CODES,
    DatePrecision,
    DocType,
    StructuredFederalCitation,
    parse_structured_federal_citation,
    validate_jurisdiction,
)

logger = logging.getLogger(__name__)

DEFAULT_STATEMENT_TIMEOUT_MS = 400
_EMBED_STATE_CACHE_TTL_SECONDS = 5.0


class SearchMode(StrEnum):
    AUTO = "auto"
    LEXICAL = "lexical"
    SEMANTIC = "semantic"
    HYBRID = "hybrid"


class RetrievalTimeoutError(RuntimeError):
    """Raised when a PostgreSQL retrieval query exceeds statement_timeout."""


class SemanticSearchUnavailableError(RuntimeError):
    """Raised when semantic search is explicitly requested without configured/indexed embeddings."""


class EvidenceQuery(BaseModel):
    """Structured retrieval query for legal statutes, regulations, and cases."""

    q: str | None = None
    citation: str | None = None
    jurisdictions: list[str] | None = None
    doc_types: list[DocType] | None = None
    date_from: date | None = None
    date_to: date | None = None
    recency_weight: float = Field(default=0.15, ge=0.0, le=2.0)
    limit: int = Field(default=20, ge=1, le=100)
    offset: int = Field(default=0, ge=0)
    include_full_text: bool = False
    search_mode: SearchMode = SearchMode.AUTO
    semantic_weight: float = Field(default=0.5, ge=0.0, le=1.0)
    rrf_k: int = Field(default=60, ge=1, le=200)

    @field_validator("q", "citation", mode="before")
    @classmethod
    def _clean_optional_text(cls, value: Any) -> str | None:
        if value is None:
            return None
        cleaned = " ".join(str(value).replace("\x00", "").split())
        return cleaned or None

    @field_validator("jurisdictions", mode="before")
    @classmethod
    def _validate_jurisdictions(cls, value: Any) -> list[str] | None:
        if value is None:
            return None
        items = [validate_jurisdiction(str(item)) for item in value if str(item).strip()]
        if not items:
            return None
        seen: set[str] = set()
        deduped: list[str] = []
        for item in items:
            if item not in seen:
                seen.add(item)
                deduped.append(item)
        return deduped

    @field_validator("doc_types", mode="before")
    @classmethod
    def _clean_doc_types(cls, value: Any) -> list[DocType] | None:
        if value is None:
            return None
        items = [DocType(item) for item in value]
        return items or None

    @field_validator("search_mode", mode="before")
    @classmethod
    def _clean_search_mode(cls, value: Any) -> SearchMode:
        if value is None:
            return SearchMode.AUTO
        if isinstance(value, SearchMode):
            return value
        return SearchMode(str(value).strip().lower())

    @model_validator(mode="after")
    def _validate_date_range(self) -> EvidenceQuery:
        if self.date_from is not None and self.date_to is not None:
            if self.date_from > self.date_to:
                raise ValueError("date_from must be <= date_to")
        return self


class EvidenceItem(BaseModel):
    """Structured legal evidence payload with exact citation and provenance."""

    evidence_id: int
    jurisdiction: str
    doc_type: DocType
    doc_subtype: str
    canonical_id: str
    citation: str
    docket_number: str | None = None
    title: str
    effective_or_decision_date: date
    date_precision: DatePrecision
    source_name: str
    source_url: str
    court_or_agency: str | None = None
    parties: list[str] = Field(default_factory=list)
    summary: str = ""
    snippet: str = ""
    full_text: str | None = None
    relevance_score: float = 0.0
    lexical_score: float | None = None
    semantic_score: float | None = None
    matched_chunk_text: str | None = None
    retrieval_mode: str = "lexical"
    provenance: dict[str, Any] = Field(default_factory=dict)


class EvidenceSearchResponse(BaseModel):
    """Search response containing ranked evidence items and timing telemetry."""

    items: list[EvidenceItem]
    count: int
    limit: int
    offset: int
    elapsed_ms: float
    query: EvidenceQuery
    effective_search_mode: str = "lexical"


class CollectionRunSummary(BaseModel):
    """Summary of a recorded collection run."""

    run_id: str
    started_at: datetime
    finished_at: datetime | None = None
    status: str
    scope: dict[str, Any] = Field(default_factory=dict)
    stats: dict[str, Any] = Field(default_factory=dict)
    errors: list[dict[str, Any]] = Field(default_factory=list)


class CoverageStats(BaseModel):
    """Database coverage breakdown across federal, all 50 states, and cases."""

    total_documents: int
    by_doc_type: dict[str, int] = Field(default_factory=dict)
    by_doc_subtype: dict[str, int] = Field(default_factory=dict)
    by_jurisdiction: dict[str, int] = Field(default_factory=dict)
    states_represented: int
    total_states: int = 50
    missing_states: list[str] = Field(default_factory=list)
    latest_runs: list[CollectionRunSummary] = Field(default_factory=list)


def _dedupe_preserve_order(values: list[str]) -> list[str]:
    seen: set[str] = set()
    deduped: list[str] = []
    for item in values:
        if item not in seen:
            seen.add(item)
            deduped.append(item)
    return deduped


def _build_structured_citation_params(
    raw_citation: str,
    parsed: StructuredFederalCitation,
) -> dict[str, list[str]]:
    return {
        "structured_canonical_ids": _dedupe_preserve_order(
            [
                raw_citation.upper(),
                *(cid.upper() for cid in parsed.candidate_canonical_ids),
            ]
        ),
        "structured_citations_lower": _dedupe_preserve_order(
            [
                raw_citation.lower(),
                *(c.lower() for c in parsed.candidate_citations),
            ]
        ),
        "structured_citations_exact": _dedupe_preserve_order(
            [raw_citation, *parsed.candidate_citations]
        ),
    }


def _build_common_filter_clauses(
    query: EvidenceQuery, *, alias: str = ""
) -> tuple[list[str], dict[str, Any]]:
    prefix = f"{alias}." if alias else ""
    conditions: list[str] = []
    params: dict[str, Any] = {}

    if query.jurisdictions:
        conditions.append(f"{prefix}jurisdiction = ANY(%(jurisdictions)s)")
        params["jurisdictions"] = list(query.jurisdictions)

    if query.doc_types:
        conditions.append(f"{prefix}doc_type = ANY(%(doc_types)s)")
        params["doc_types"] = [str(dt) for dt in query.doc_types]

    if query.date_from is not None:
        conditions.append(f"{prefix}effective_or_decision_date >= %(date_from)s")
        params["date_from"] = query.date_from

    if query.date_to is not None:
        conditions.append(f"{prefix}effective_or_decision_date <= %(date_to)s")
        params["date_to"] = query.date_to

    if query.citation is not None:
        parsed_citation = parse_structured_federal_citation(query.citation)
        params["citation"] = query.citation
        if parsed_citation is not None:
            params.update(
                _build_structured_citation_params(query.citation, parsed_citation)
            )
            conditions.append(
                "("
                f"upper({prefix}canonical_id) = ANY(%(structured_canonical_ids)s) "
                f"OR lower({prefix}citation) = ANY(%(structured_citations_lower)s) "
                f"OR ({prefix}docket_number IS NOT NULL AND lower({prefix}docket_number) = lower(%(citation)s)) "
                f"OR {prefix}citations_referenced @> ARRAY[%(citation)s]::text[] "
                f"OR {prefix}citations_referenced && %(structured_citations_exact)s::text[]"
                ")"
            )
        else:
            conditions.append(
                "("
                f"upper({prefix}canonical_id) = upper(%(citation)s) "
                f"OR lower({prefix}citation) = lower(%(citation)s) "
                f"OR ({prefix}docket_number IS NOT NULL AND lower({prefix}docket_number) = lower(%(citation)s)) "
                f"OR {prefix}citations_referenced @> ARRAY[%(citation)s]::text[] "
                f"OR {prefix}citation %% %(citation)s "
                f"OR ({prefix}docket_number IS NOT NULL AND {prefix}docket_number %% %(citation)s)"
                ")"
            )

    return conditions, params


def build_search_query_sql(query: EvidenceQuery) -> tuple[str, dict[str, Any]]:
    """Build two-stage CTE lexical search SQL and bind parameters for EvidenceQuery."""
    common_conditions, params = _build_common_filter_clauses(query)
    params.update(
        {
            "recency_weight": float(query.recency_weight),
            "limit": int(query.limit),
            "offset": int(query.offset),
        }
    )

    full_text_sql = "d.content_text" if query.include_full_text else "NULL::text"

    if query.q is not None:
        params["q"] = query.q
        params["fts_cap"] = max((int(query.limit) + int(query.offset)) * 20, 500)
        q_parsed = parse_structured_federal_citation(query.q)

        fts_where = " AND ".join(
            [*common_conditions, "search_vector @@ websearch_to_tsquery('english', %(q)s)"]
        )
        if q_parsed is not None:
            q_struct_params = _build_structured_citation_params(query.q, q_parsed)
            params["q_structured_canonical_ids"] = q_struct_params[
                "structured_canonical_ids"
            ]
            params["q_structured_citations_lower"] = q_struct_params[
                "structured_citations_lower"
            ]
            cite_where = " AND ".join(
                [
                    *common_conditions,
                    "(upper(canonical_id) = ANY(%(q_structured_canonical_ids)s) "
                    "OR lower(citation) = ANY(%(q_structured_citations_lower)s))",
                ]
            )
            trgm_union_sql = f"SELECT id FROM legal_documents WHERE {cite_where}"
        else:
            cite_where = " AND ".join([*common_conditions, "citation %% %(q)s"])
            docket_where = " AND ".join(
                [*common_conditions, "docket_number IS NOT NULL AND docket_number %% %(q)s"]
            )
            title_where = " AND ".join([*common_conditions, "title %% %(q)s"])
            trgm_union_sql = (
                f"SELECT id FROM legal_documents WHERE {cite_where}\n"
                f"                UNION\n"
                f"                SELECT id FROM legal_documents WHERE {docket_where}\n"
                f"                UNION\n"
                f"                SELECT id FROM legal_documents WHERE {title_where}"
            )

        snippet_sql = (
            "ts_headline(\n"
            "        'english',\n"
            "        left(d.content_text, 20000),\n"
            "        websearch_to_tsquery('english', %(q)s),\n"
            "        'MaxWords=45, MinWords=15, MaxFragments=2'\n"
            "    )"
        )

        sql = f"""
WITH ranked AS (
    SELECT
        id,
        effective_or_decision_date,
        lexical_score,
        (
            lexical_score
            + (
                (CASE WHEN date_precision = 'estimated' THEN 0.1 ELSE 1.0 END)
                * (%(recency_weight)s::double precision / (1.0 + GREATEST(0, CURRENT_DATE - effective_or_decision_date) / 365.0))
            )
        )::double precision AS relevance_score
    FROM (
        SELECT
            COALESCE(f.id, t.id) AS id,
            COALESCE(f.effective_or_decision_date, t.effective_or_decision_date) AS effective_or_decision_date,
            COALESCE(f.date_precision, t.date_precision) AS date_precision,
            (COALESCE(f.fts_score, 0.0) + COALESCE(t.trgm_score, 0.0))::double precision AS lexical_score
        FROM (
            SELECT
                id,
                effective_or_decision_date,
                date_precision,
                COALESCE(ts_rank(search_vector, websearch_to_tsquery('english', %(q)s)), 0.0)::double precision AS fts_score
            FROM legal_documents
            WHERE {fts_where}
            ORDER BY fts_score DESC, effective_or_decision_date DESC, id DESC
            LIMIT %(fts_cap)s
        ) f
        FULL OUTER JOIN (
            SELECT
                d2.id,
                d2.effective_or_decision_date,
                d2.date_precision,
                (
                    0.6 * COALESCE(similarity(d2.citation, %(q)s), 0.0)
                    + 0.4 * COALESCE(similarity(coalesce(d2.docket_number, ''), %(q)s), 0.0)
                    + 0.3 * COALESCE(similarity(d2.title, %(q)s), 0.0)
                )::double precision AS trgm_score
            FROM (
                {trgm_union_sql}
            ) trgm_ids
            JOIN legal_documents d2 ON d2.id = trgm_ids.id
        ) t ON t.id = f.id
    ) c
    ORDER BY relevance_score DESC, effective_or_decision_date DESC, id DESC
    LIMIT %(limit)s OFFSET %(offset)s
)
SELECT
    d.id AS evidence_id,
    d.jurisdiction,
    d.doc_type,
    d.doc_subtype,
    d.canonical_id,
    d.citation,
    d.docket_number,
    d.title,
    d.effective_or_decision_date,
    d.date_precision,
    d.source_name,
    d.source_url,
    d.court_or_agency,
    d.parties,
    d.summary,
    {snippet_sql} AS snippet,
    {full_text_sql} AS full_text,
    r.relevance_score,
    d.citations_referenced,
    d.content_hash,
    d.raw_metadata,
    d.created_at,
    d.updated_at,
    r.lexical_score,
    NULL::double precision AS semantic_score,
    NULL::text AS matched_chunk_text,
    'lexical'::text AS retrieval_mode
FROM ranked r
JOIN legal_documents d ON d.id = r.id
ORDER BY r.relevance_score DESC, r.effective_or_decision_date DESC, r.id DESC
""".strip()
        return sql, params

    recency_score_sql = (
        "(\n"
        "            (CASE WHEN date_precision = 'estimated' THEN 0.1 ELSE 1.0 END)\n"
        "            * (%(recency_weight)s::double precision / (1.0 + GREATEST(0, CURRENT_DATE - effective_or_decision_date) / 365.0))\n"
        "        )"
    )
    where_sql = f"WHERE {' AND '.join(common_conditions)}" if common_conditions else ""
    snippet_sql = "left(CASE WHEN d.summary <> '' THEN d.summary ELSE d.content_text END, 400)"

    sql = f"""
WITH ranked AS (
    SELECT
        id,
        effective_or_decision_date,
        0.0::double precision AS lexical_score,
        (0.0::double precision + {recency_score_sql})::double precision AS relevance_score
    FROM legal_documents
    {where_sql}
    ORDER BY relevance_score DESC, effective_or_decision_date DESC, id DESC
    LIMIT %(limit)s OFFSET %(offset)s
)
SELECT
    d.id AS evidence_id,
    d.jurisdiction,
    d.doc_type,
    d.doc_subtype,
    d.canonical_id,
    d.citation,
    d.docket_number,
    d.title,
    d.effective_or_decision_date,
    d.date_precision,
    d.source_name,
    d.source_url,
    d.court_or_agency,
    d.parties,
    d.summary,
    {snippet_sql} AS snippet,
    {full_text_sql} AS full_text,
    r.relevance_score,
    d.citations_referenced,
    d.content_hash,
    d.raw_metadata,
    d.created_at,
    d.updated_at,
    r.lexical_score,
    NULL::double precision AS semantic_score,
    NULL::text AS matched_chunk_text,
    'lexical'::text AS retrieval_mode
FROM ranked r
JOIN legal_documents d ON d.id = r.id
ORDER BY r.relevance_score DESC, r.effective_or_decision_date DESC, r.id DESC
""".strip()

    return sql, params


def build_semantic_or_hybrid_query_sql(
    query: EvidenceQuery,
    *,
    query_vector_literal: str,
    embedding_model: str,
    embedding_dim: int,
    mode: SearchMode,
) -> tuple[str, dict[str, Any]]:
    """Build PostgreSQL pgvector semantic or Reciprocal Rank Fusion (RRF) hybrid search SQL.

    Inlines validated `embedding_model` and `embedding_dim` literals in the chunk predicate so
    PostgreSQL's planner proves partial expression HNSW index eligibility on every query.
    """
    if mode not in (SearchMode.SEMANTIC, SearchMode.HYBRID):
        raise ValueError(f"Expected SEMANTIC or HYBRID mode, got {mode}")
    if not query.q:
        raise ValueError("query.q must be non-empty for semantic or hybrid search")

    cast_type = vector_cast_type(embedding_dim)
    escaped_model = embedding_model.replace("'", "''")
    dim_int = int(embedding_dim)
    candidate_limit = max((query.limit + query.offset) * 4, 60)
    chunk_candidate_limit = max(candidate_limit * 2, 120)

    doc_filters_d, params = _build_common_filter_clauses(query, alias="d")
    doc_filters_bare, _ = _build_common_filter_clauses(query, alias="")
    params.update(
        {
            "q": query.q,
            "query_vec": query_vector_literal,
            "recency_weight": float(query.recency_weight),
            "semantic_weight": float(query.semantic_weight),
            "rrf_k": int(query.rrf_k),
            "limit": int(query.limit),
            "offset": int(query.offset),
            "candidate_limit": int(candidate_limit),
            "chunk_candidate_limit": int(chunk_candidate_limit),
        }
    )

    doc_filter_and_d = f"AND {' AND '.join(doc_filters_d)}" if doc_filters_d else ""
    full_text_sql = "d.content_text" if query.include_full_text else "NULL::text"

    semantic_ctes = f"""
semantic_raw AS (
    SELECT
        c.document_id,
        c.chunk_text,
        (1.0 - ((c.embedding::{cast_type}) <=> %(query_vec)s::{cast_type}))::double precision AS sem_sim
    FROM legal_document_chunks c
    JOIN legal_documents d ON d.id = c.document_id
    WHERE c.embedding_model = '{escaped_model}'
      AND c.embedding_dim = {dim_int}
      {doc_filter_and_d}
    ORDER BY (c.embedding::{cast_type}) <=> %(query_vec)s::{cast_type}
    LIMIT %(chunk_candidate_limit)s
),
semantic_dedup AS (
    SELECT DISTINCT ON (document_id)
        document_id AS id,
        chunk_text AS matched_chunk_text,
        sem_sim AS semantic_score
    FROM semantic_raw
    ORDER BY document_id, sem_sim DESC
),
semantic_ranked AS (
    SELECT
        id,
        matched_chunk_text,
        semantic_score,
        ROW_NUMBER() OVER (ORDER BY semantic_score DESC, id DESC) AS sem_rank
    FROM semantic_dedup
    ORDER BY semantic_score DESC, id DESC
    LIMIT %(candidate_limit)s
)
""".strip()

    if mode == SearchMode.SEMANTIC:
        sql = f"""
WITH {semantic_ctes},
ranked AS (
    SELECT
        d.id,
        d.effective_or_decision_date,
        NULL::double precision AS lexical_score,
        s.semantic_score,
        s.matched_chunk_text,
        (
            s.semantic_score
            + (
                (CASE WHEN d.date_precision = 'estimated' THEN 0.1 ELSE 1.0 END)
                * (%(recency_weight)s::double precision / (1.0 + GREATEST(0, CURRENT_DATE - d.effective_or_decision_date) / 365.0))
                * 0.15
            )
        )::double precision AS relevance_score
    FROM semantic_ranked s
    JOIN legal_documents d ON d.id = s.id
    ORDER BY relevance_score DESC, d.effective_or_decision_date DESC, d.id DESC
    LIMIT %(limit)s OFFSET %(offset)s
)
SELECT
    d.id AS evidence_id,
    d.jurisdiction,
    d.doc_type,
    d.doc_subtype,
    d.canonical_id,
    d.citation,
    d.docket_number,
    d.title,
    d.effective_or_decision_date,
    d.date_precision,
    d.source_name,
    d.source_url,
    d.court_or_agency,
    d.parties,
    d.summary,
    left(COALESCE(r.matched_chunk_text, CASE WHEN d.summary <> '' THEN d.summary ELSE d.content_text END), 450) AS snippet,
    {full_text_sql} AS full_text,
    r.relevance_score,
    d.citations_referenced,
    d.content_hash,
    d.raw_metadata,
    d.created_at,
    d.updated_at,
    r.lexical_score,
    r.semantic_score,
    r.matched_chunk_text,
    'semantic'::text AS retrieval_mode
FROM ranked r
JOIN legal_documents d ON d.id = r.id
ORDER BY r.relevance_score DESC, r.effective_or_decision_date DESC, r.id DESC
""".strip()
        return sql, params

    # HYBRID mode: Reciprocal Rank Fusion (RRF) of split FTS+trigram lexical and pgvector semantic candidates
    q_parsed = parse_structured_federal_citation(query.q)
    fts_where = " AND ".join(
        [*doc_filters_bare, "search_vector @@ websearch_to_tsquery('english', %(q)s)"]
    )
    if q_parsed is not None:
        q_struct_params = _build_structured_citation_params(query.q, q_parsed)
        params["q_structured_canonical_ids"] = q_struct_params[
            "structured_canonical_ids"
        ]
        params["q_structured_citations_lower"] = q_struct_params[
            "structured_citations_lower"
        ]
        cite_where = " AND ".join(
            [
                *doc_filters_bare,
                "(upper(canonical_id) = ANY(%(q_structured_canonical_ids)s) "
                "OR lower(citation) = ANY(%(q_structured_citations_lower)s))",
            ]
        )
        trgm_union_sql = f"SELECT id FROM legal_documents WHERE {cite_where}"
    else:
        cite_where = " AND ".join([*doc_filters_bare, "citation %% %(q)s"])
        docket_where = " AND ".join(
            [*doc_filters_bare, "docket_number IS NOT NULL AND docket_number %% %(q)s"]
        )
        title_where = " AND ".join([*doc_filters_bare, "title %% %(q)s"])
        trgm_union_sql = (
            f"SELECT id FROM legal_documents WHERE {cite_where}\n"
            f"        UNION\n"
            f"        SELECT id FROM legal_documents WHERE {docket_where}\n"
            f"        UNION\n"
            f"        SELECT id FROM legal_documents WHERE {title_where}"
        )

    sql = f"""
WITH lexical_fts AS (
    SELECT
        id,
        effective_or_decision_date,
        COALESCE(ts_rank(search_vector, websearch_to_tsquery('english', %(q)s)), 0.0)::double precision AS fts_score
    FROM legal_documents
    WHERE {fts_where}
    ORDER BY fts_score DESC, effective_or_decision_date DESC, id DESC
    LIMIT %(candidate_limit)s
),
lexical_trgm AS (
    SELECT
        d2.id,
        d2.effective_or_decision_date,
        (
            0.6 * COALESCE(similarity(d2.citation, %(q)s), 0.0)
            + 0.4 * COALESCE(similarity(coalesce(d2.docket_number, ''), %(q)s), 0.0)
            + 0.3 * COALESCE(similarity(d2.title, %(q)s), 0.0)
        )::double precision AS trgm_score
    FROM (
        {trgm_union_sql}
    ) trgm_ids
    JOIN legal_documents d2 ON d2.id = trgm_ids.id
),
lexical_raw AS (
    SELECT
        COALESCE(f.id, t.id) AS id,
        COALESCE(f.effective_or_decision_date, t.effective_or_decision_date) AS effective_or_decision_date,
        (COALESCE(f.fts_score, 0.0) + COALESCE(t.trgm_score, 0.0))::double precision AS lexical_score
    FROM lexical_fts f
    FULL OUTER JOIN lexical_trgm t ON t.id = f.id
    ORDER BY lexical_score DESC, effective_or_decision_date DESC, id DESC
    LIMIT %(candidate_limit)s
),
lexical_ranked AS (
    SELECT
        id,
        lexical_score,
        ROW_NUMBER() OVER (ORDER BY lexical_score DESC, id DESC) AS lex_rank
    FROM lexical_raw
),
{semantic_ctes},
fused AS (
    SELECT
        COALESCE(l.id, s.id) AS id,
        l.lexical_score,
        s.semantic_score,
        s.matched_chunk_text,
        (
            COALESCE((1.0 - %(semantic_weight)s::double precision) / (%(rrf_k)s::double precision + l.lex_rank), 0.0)
            + COALESCE(%(semantic_weight)s::double precision / (%(rrf_k)s::double precision + s.sem_rank), 0.0)
        )::double precision AS rrf_score
    FROM lexical_ranked l
    FULL OUTER JOIN semantic_ranked s ON s.id = l.id
),
ranked AS (
    SELECT
        d.id,
        d.effective_or_decision_date,
        f.lexical_score,
        f.semantic_score,
        f.matched_chunk_text,
        (
            f.rrf_score
            + (
                (CASE WHEN d.date_precision = 'estimated' THEN 0.1 ELSE 1.0 END)
                * (%(recency_weight)s::double precision / (1.0 + GREATEST(0, CURRENT_DATE - d.effective_or_decision_date) / 365.0))
                * 0.015
            )
        )::double precision AS relevance_score
    FROM fused f
    JOIN legal_documents d ON d.id = f.id
    ORDER BY relevance_score DESC, d.effective_or_decision_date DESC, d.id DESC
    LIMIT %(limit)s OFFSET %(offset)s
)
SELECT
    d.id AS evidence_id,
    d.jurisdiction,
    d.doc_type,
    d.doc_subtype,
    d.canonical_id,
    d.citation,
    d.docket_number,
    d.title,
    d.effective_or_decision_date,
    d.date_precision,
    d.source_name,
    d.source_url,
    d.court_or_agency,
    d.parties,
    d.summary,
    CASE
        WHEN r.lexical_score IS NOT NULL THEN ts_headline(
            'english',
            left(COALESCE(r.matched_chunk_text, d.content_text), 20000),
            websearch_to_tsquery('english', %(q)s),
            'MaxWords=45, MinWords=15, MaxFragments=2'
        )
        ELSE left(COALESCE(r.matched_chunk_text, CASE WHEN d.summary <> '' THEN d.summary ELSE d.content_text END), 450)
    END AS snippet,
    {full_text_sql} AS full_text,
    r.relevance_score,
    d.citations_referenced,
    d.content_hash,
    d.raw_metadata,
    d.created_at,
    d.updated_at,
    r.lexical_score,
    r.semantic_score,
    r.matched_chunk_text,
    'hybrid'::text AS retrieval_mode
FROM ranked r
JOIN legal_documents d ON d.id = r.id
ORDER BY r.relevance_score DESC, r.effective_or_decision_date DESC, r.id DESC
""".strip()

    return sql, params


def build_citation_lookup_sql(
    citation: str,
    *,
    jurisdiction: str | None = None,
    limit: int = 10,
    include_full_text: bool = False,
) -> tuple[str, dict[str, Any]]:
    """Build two-stage CTE SQL for exact and fuzzy citation/docket lookup."""
    cleaned_citation = " ".join(citation.replace("\x00", "").split())
    if not cleaned_citation:
        raise ValueError("citation must not be empty")
    if limit < 1 or limit > 100:
        raise ValueError("limit must be between 1 and 100")

    parsed = parse_structured_federal_citation(cleaned_citation)

    params: dict[str, Any] = {
        "citation": cleaned_citation,
        "limit": int(limit),
    }

    if parsed is not None:
        params.update(_build_structured_citation_params(cleaned_citation, parsed))
        conditions = [
            "("
            "upper(canonical_id) = ANY(%(structured_canonical_ids)s) "
            "OR lower(citation) = ANY(%(structured_citations_lower)s) "
            "OR (docket_number IS NOT NULL AND lower(docket_number) = lower(%(citation)s)) "
            "OR citations_referenced @> ARRAY[%(citation)s]::text[] "
            "OR citations_referenced && %(structured_citations_exact)s::text[]"
            ")"
        ]
        exact_priority_sql = (
            "CASE\n"
            "                WHEN upper(canonical_id) = ANY(%(structured_canonical_ids)s)\n"
            "                    OR lower(citation) = ANY(%(structured_citations_lower)s)\n"
            "                    OR (docket_number IS NOT NULL AND lower(docket_number) = lower(%(citation)s))\n"
            "                THEN 2\n"
            "                WHEN citations_referenced @> ARRAY[%(citation)s]::text[]\n"
            "                    OR citations_referenced && %(structured_citations_exact)s::text[]\n"
            "                THEN 1\n"
            "                ELSE 0\n"
            "            END"
        )
    else:
        conditions = [
            "("
            "upper(canonical_id) = upper(%(citation)s) "
            "OR lower(citation) = lower(%(citation)s) "
            "OR (docket_number IS NOT NULL AND lower(docket_number) = lower(%(citation)s)) "
            "OR citations_referenced @> ARRAY[%(citation)s]::text[] "
            "OR citation %% %(citation)s "
            "OR (docket_number IS NOT NULL AND docket_number %% %(citation)s)"
            ")"
        ]
        exact_priority_sql = (
            "CASE\n"
            "                WHEN upper(canonical_id) = upper(%(citation)s)\n"
            "                    OR lower(citation) = lower(%(citation)s)\n"
            "                    OR (docket_number IS NOT NULL AND lower(docket_number) = lower(%(citation)s))\n"
            "                THEN 2\n"
            "                WHEN citations_referenced @> ARRAY[%(citation)s]::text[]\n"
            "                THEN 1\n"
            "                ELSE 0\n"
            "            END"
        )

    if jurisdiction is not None and jurisdiction.strip():
        params["jurisdiction"] = validate_jurisdiction(jurisdiction)
        conditions.append("jurisdiction = %(jurisdiction)s")

    where_sql = " AND ".join(conditions)
    full_text_sql = "d.content_text" if include_full_text else "NULL::text"

    sql = f"""
WITH ranked AS (
    SELECT
        id,
        effective_or_decision_date,
        (
            {exact_priority_sql}
        ) AS exact_priority,
        (
            GREATEST(
                COALESCE(similarity(citation, %(citation)s), 0.0),
                COALESCE(similarity(coalesce(docket_number, ''), %(citation)s), 0.0)
            )
            + (
                (CASE WHEN date_precision = 'estimated' THEN 0.1 ELSE 1.0 END)
                * (0.15 / (1.0 + GREATEST(0, CURRENT_DATE - effective_or_decision_date) / 365.0))
            )
        )::double precision AS sim_recency_score
    FROM legal_documents
    WHERE {where_sql}
    ORDER BY exact_priority DESC, sim_recency_score DESC, effective_or_decision_date DESC, id DESC
    LIMIT %(limit)s
)
SELECT
    d.id AS evidence_id,
    d.jurisdiction,
    d.doc_type,
    d.doc_subtype,
    d.canonical_id,
    d.citation,
    d.docket_number,
    d.title,
    d.effective_or_decision_date,
    d.date_precision,
    d.source_name,
    d.source_url,
    d.court_or_agency,
    d.parties,
    d.summary,
    left(CASE WHEN d.summary <> '' THEN d.summary ELSE d.content_text END, 400) AS snippet,
    {full_text_sql} AS full_text,
    (r.exact_priority::double precision + r.sim_recency_score)::double precision AS relevance_score,
    d.citations_referenced,
    d.content_hash,
    d.raw_metadata,
    d.created_at,
    d.updated_at,
    (r.exact_priority::double precision + r.sim_recency_score)::double precision AS lexical_score,
    NULL::double precision AS semantic_score,
    NULL::text AS matched_chunk_text,
    'citation'::text AS retrieval_mode
FROM ranked r
JOIN legal_documents d ON d.id = r.id
ORDER BY r.exact_priority DESC, r.sim_recency_score DESC, r.effective_or_decision_date DESC, r.id DESC
""".strip()

    return sql, params


_GET_DOCUMENT_SQL = """
SELECT
    id AS evidence_id,
    jurisdiction,
    doc_type,
    doc_subtype,
    canonical_id,
    citation,
    docket_number,
    title,
    effective_or_decision_date,
    date_precision,
    source_name,
    source_url,
    court_or_agency,
    parties,
    summary,
    left(CASE WHEN summary <> '' THEN summary ELSE content_text END, 400) AS snippet,
    content_text AS full_text,
    1.0::double precision AS relevance_score,
    citations_referenced,
    content_hash,
    raw_metadata,
    created_at,
    updated_at,
    NULL::double precision AS lexical_score,
    NULL::double precision AS semantic_score,
    NULL::text AS matched_chunk_text,
    'document'::text AS retrieval_mode
FROM legal_documents
WHERE id = %(document_id)s
""".strip()

_STATS_BY_DOC_TYPE_SQL = """
SELECT doc_type, COUNT(*)::bigint
FROM legal_documents
GROUP BY doc_type
ORDER BY doc_type
""".strip()

_STATS_BY_DOC_SUBTYPE_SQL = """
SELECT doc_subtype, COUNT(*)::bigint
FROM legal_documents
GROUP BY doc_subtype
ORDER BY doc_subtype
""".strip()

_STATS_BY_JURISDICTION_SQL = """
SELECT jurisdiction, COUNT(*)::bigint
FROM legal_documents
GROUP BY jurisdiction
ORDER BY jurisdiction
""".strip()

_STATS_LATEST_RUNS_SQL = """
SELECT run_id::text, started_at, finished_at, status, scope, stats, errors
FROM collection_runs
ORDER BY started_at DESC
LIMIT 10
""".strip()

_DETECT_MODEL_CHUNKS_SQL = """
SELECT embedding_dim, COUNT(*)::bigint
FROM legal_document_chunks
WHERE embedding_model = %s
GROUP BY embedding_dim
ORDER BY COUNT(*) DESC
LIMIT 1
""".strip()


def _row_to_evidence_item(row: tuple[Any, ...]) -> EvidenceItem:
    lexical_score = float(row[23]) if len(row) > 23 and row[23] is not None else None
    semantic_score = float(row[24]) if len(row) > 24 and row[24] is not None else None
    matched_chunk = str(row[25]) if len(row) > 25 and row[25] is not None else None
    retrieval_mode = str(row[26]) if len(row) > 26 and row[26] is not None else "lexical"

    return EvidenceItem(
        evidence_id=int(row[0]),
        jurisdiction=row[1],
        doc_type=DocType(row[2]),
        doc_subtype=row[3],
        canonical_id=row[4],
        citation=row[5],
        docket_number=row[6],
        title=row[7],
        effective_or_decision_date=row[8],
        date_precision=DatePrecision(row[9]),
        source_name=row[10],
        source_url=row[11],
        court_or_agency=row[12],
        parties=list(row[13]) if row[13] is not None else [],
        summary=row[14] or "",
        snippet=row[15] or "",
        full_text=row[16],
        relevance_score=float(row[17]) if row[17] is not None else 0.0,
        lexical_score=lexical_score,
        semantic_score=semantic_score,
        matched_chunk_text=matched_chunk,
        retrieval_mode=retrieval_mode,
        provenance={
            "source_name": row[10],
            "source_url": row[11],
            "canonical_id": row[4],
            "content_hash": row[19],
            "citations_referenced": list(row[18]) if row[18] is not None else [],
            "raw_metadata": dict(row[20]) if row[20] is not None else {},
            "created_at": row[21].isoformat() if row[21] is not None else None,
            "updated_at": row[22].isoformat() if row[22] is not None else None,
        },
    )


def _build_coverage_stats(
    doc_type_rows: list[tuple[Any, ...]],
    doc_subtype_rows: list[tuple[Any, ...]],
    jurisdiction_rows: list[tuple[Any, ...]],
    run_rows: list[tuple[Any, ...]],
) -> CoverageStats:
    by_doc_type = {str(row[0]): int(row[1]) for row in doc_type_rows}
    by_doc_subtype = {str(row[0]): int(row[1]) for row in doc_subtype_rows}
    by_jurisdiction = {str(row[0]): int(row[1]) for row in jurisdiction_rows}

    total_documents = sum(by_doc_type.values())
    all_state_jurisdictions = sorted(f"US-{code}" for code in US_STATE_CODES)
    represented = sum(
        1 for jur in all_state_jurisdictions if by_jurisdiction.get(jur, 0) > 0
    )
    missing_states = [
        jur for jur in all_state_jurisdictions if by_jurisdiction.get(jur, 0) == 0
    ]

    latest_runs = [
        CollectionRunSummary(
            run_id=str(row[0]),
            started_at=row[1],
            finished_at=row[2],
            status=str(row[3]),
            scope=dict(row[4]) if row[4] is not None else {},
            stats=dict(row[5]) if row[5] is not None else {},
            errors=list(row[6]) if row[6] is not None else [],
        )
        for row in run_rows
    ]

    return CoverageStats(
        total_documents=total_documents,
        by_doc_type=by_doc_type,
        by_doc_subtype=by_doc_subtype,
        by_jurisdiction=by_jurisdiction,
        states_represented=represented,
        total_states=len(US_STATE_CODES),
        missing_states=missing_states,
        latest_runs=latest_runs,
    )


def _validate_timeout_ms(statement_timeout_ms: int) -> int:
    value = int(statement_timeout_ms)
    if value < 1:
        raise ValueError("statement_timeout_ms must be >= 1")
    return value


class _CachedEmbeddingState:
    __slots__ = ("config", "active_dim", "has_chunks", "client", "checked_at")

    def __init__(
        self,
        config: EmbeddingProviderConfig,
        active_dim: int | None,
        has_chunks: bool,
        client: ExternalEmbeddingClient | None,
        checked_at: float,
    ) -> None:
        self.config = config
        self.active_dim = active_dim
        self.has_chunks = has_chunks
        self.client = client
        self.checked_at = checked_at


class LegalEvidenceRetriever:
    """Synchronous fast lexical + pgvector hybrid retrieval engine over PostgreSQL."""

    def __init__(
        self,
        pool: ConnectionPool,
        *,
        statement_timeout_ms: int = DEFAULT_STATEMENT_TIMEOUT_MS,
        settings: Settings | None = None,
        config_store: EmbeddingConfigStore | None = None,
        embedding_client: ExternalEmbeddingClient | None = None,
    ) -> None:
        self._pool = pool
        self._statement_timeout_ms = _validate_timeout_ms(statement_timeout_ms)
        self._settings = settings or get_settings()
        self._config_store = config_store or EmbeddingConfigStore(self._settings)
        self._injected_embedding_client = embedding_client
        self._embed_state: _CachedEmbeddingState | None = None

    def invalidate_embedding_cache(self) -> None:
        self._embed_state = None

    def _timeout_sql(self) -> str:
        return f"SET LOCAL statement_timeout = '{self._statement_timeout_ms}ms'"

    def _get_embedding_state_sync(self) -> _CachedEmbeddingState:
        now = time.monotonic()
        if (
            self._embed_state is not None
            and (now - self._embed_state.checked_at) < _EMBED_STATE_CACHE_TTL_SECONDS
        ):
            return self._embed_state

        if self._injected_embedding_client is not None:
            config = self._injected_embedding_client.config
        else:
            config = self._config_store.get_sync(
                self._pool, timeout_sql=self._timeout_sql()
            )

        active_dim = config.dimensions
        has_chunks = False
        if config.is_configured:
            try:
                with self._pool.connection() as conn:
                    row = conn.execute(
                        _DETECT_MODEL_CHUNKS_SQL, (config.model_name,)
                    ).fetchone()
                    if row is not None and int(row[1]) > 0:
                        has_chunks = True
                        active_dim = int(row[0])
            except Exception:
                has_chunks = False

        client = self._injected_embedding_client
        if client is None and config.is_configured:
            if (
                self._embed_state is not None
                and self._embed_state.client is not None
                and self._embed_state.config == config
            ):
                client = self._embed_state.client
            else:
                client = ExternalEmbeddingClient(config)

        self._embed_state = _CachedEmbeddingState(
            config=config,
            active_dim=active_dim,
            has_chunks=has_chunks,
            client=client,
            checked_at=now,
        )
        return self._embed_state

    def search(self, query: EvidenceQuery) -> EvidenceSearchResponse:
        t0 = time.perf_counter()
        requested_mode = query.search_mode
        effective_mode = SearchMode.LEXICAL
        query_vec_literal: str | None = None
        active_model = ""
        active_dim: int | None = None

        if query.q is not None and requested_mode != SearchMode.LEXICAL:
            state = self._get_embedding_state_sync()
            ready_for_vector = (
                state.config.is_configured
                and state.has_chunks
                and state.active_dim is not None
                and state.client is not None
            )
            if ready_for_vector and state.client is not None and state.active_dim is not None:
                try:
                    q_vec = state.client.embed_query(query.q)
                    if len(q_vec) == state.active_dim:
                        query_vec_literal = format_pgvector_literal(q_vec)
                        active_model = state.config.model_name
                        active_dim = state.active_dim
                        effective_mode = (
                            SearchMode.SEMANTIC
                            if requested_mode == SearchMode.SEMANTIC
                            else SearchMode.HYBRID
                        )
                    elif requested_mode == SearchMode.SEMANTIC:
                        raise SemanticSearchUnavailableError(
                            f"Query embedding dimension ({len(q_vec)}) does not match indexed chunks ({state.active_dim})."
                        )
                except ExternalEmbeddingError as exc:
                    if requested_mode == SearchMode.SEMANTIC:
                        raise SemanticSearchUnavailableError(str(exc)) from exc
                    logger.warning(
                        "Embedding query failed in %s mode; falling back to lexical search: %s",
                        requested_mode,
                        exc,
                    )
            elif requested_mode == SearchMode.SEMANTIC:
                if not state.config.is_configured:
                    raise SemanticSearchUnavailableError(
                        "Semantic search requires an external embedding provider. Configure URL, API Key, and Model Name at /settings or via `law-usa embedding configure`."
                    )
                raise SemanticSearchUnavailableError(
                    f"No indexed vector chunks found for model '{state.config.model_name}'. Run `law-usa embedding backfill` or trigger backfill from /settings."
                )

        if effective_mode in (SearchMode.SEMANTIC, SearchMode.HYBRID) and query_vec_literal and active_dim:
            sql, params = build_semantic_or_hybrid_query_sql(
                query,
                query_vector_literal=query_vec_literal,
                embedding_model=active_model,
                embedding_dim=active_dim,
                mode=effective_mode,
            )
            use_hnsw_iterative = True
        else:
            sql, params = build_search_query_sql(query)
            use_hnsw_iterative = False
            effective_mode = SearchMode.LEXICAL

        try:
            with self._pool.connection() as conn:
                with conn.transaction():
                    conn.execute(self._timeout_sql())
                    if use_hnsw_iterative:
                        conn.execute("SET LOCAL hnsw.iterative_scan = 'relaxed_order'")
                    rows = conn.execute(sql, params).fetchall()
        except psycopg.errors.QueryCanceled as exc:
            raise RetrievalTimeoutError(
                f"Evidence search exceeded {self._statement_timeout_ms}ms statement_timeout"
            ) from exc

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        items = [_row_to_evidence_item(row) for row in rows]
        return EvidenceSearchResponse(
            items=items,
            count=len(items),
            limit=query.limit,
            offset=query.offset,
            elapsed_ms=round(elapsed_ms, 3),
            query=query,
            effective_search_mode=str(effective_mode),
        )

    def lookup_by_citation(
        self,
        citation: str,
        jurisdiction: str | None = None,
        limit: int = 10,
        *,
        include_full_text: bool = False,
    ) -> list[EvidenceItem]:
        sql, params = build_citation_lookup_sql(
            citation,
            jurisdiction=jurisdiction,
            limit=limit,
            include_full_text=include_full_text,
        )
        try:
            with self._pool.connection() as conn:
                with conn.transaction():
                    conn.execute(self._timeout_sql())
                    rows = conn.execute(sql, params).fetchall()
        except psycopg.errors.QueryCanceled as exc:
            raise RetrievalTimeoutError(
                f"Citation lookup exceeded {self._statement_timeout_ms}ms statement_timeout"
            ) from exc
        return [_row_to_evidence_item(row) for row in rows]

    def get_document(self, document_id: int) -> EvidenceItem | None:
        try:
            with self._pool.connection() as conn:
                with conn.transaction():
                    conn.execute(self._timeout_sql())
                    row = conn.execute(
                        _GET_DOCUMENT_SQL, {"document_id": int(document_id)}
                    ).fetchone()
        except psycopg.errors.QueryCanceled as exc:
            raise RetrievalTimeoutError(
                f"Document lookup exceeded {self._statement_timeout_ms}ms statement_timeout"
            ) from exc
        return _row_to_evidence_item(row) if row is not None else None

    def get_coverage_stats(self) -> CoverageStats:
        try:
            with self._pool.connection() as conn:
                with conn.transaction():
                    conn.execute(self._timeout_sql())
                    doc_type_rows = conn.execute(_STATS_BY_DOC_TYPE_SQL).fetchall()
                    doc_subtype_rows = conn.execute(_STATS_BY_DOC_SUBTYPE_SQL).fetchall()
                    jurisdiction_rows = conn.execute(_STATS_BY_JURISDICTION_SQL).fetchall()
                    run_rows = conn.execute(_STATS_LATEST_RUNS_SQL).fetchall()
        except psycopg.errors.QueryCanceled as exc:
            raise RetrievalTimeoutError(
                f"Coverage stats exceeded {self._statement_timeout_ms}ms statement_timeout"
            ) from exc
        return _build_coverage_stats(
            doc_type_rows, doc_subtype_rows, jurisdiction_rows, run_rows
        )


class AsyncLegalEvidenceRetriever:
    """Asynchronous fast lexical + pgvector hybrid retrieval engine over PostgreSQL."""

    def __init__(
        self,
        pool: AsyncConnectionPool,
        *,
        statement_timeout_ms: int = DEFAULT_STATEMENT_TIMEOUT_MS,
        settings: Settings | None = None,
        config_store: EmbeddingConfigStore | None = None,
        embedding_client: ExternalEmbeddingClient | None = None,
    ) -> None:
        self._pool = pool
        self._statement_timeout_ms = _validate_timeout_ms(statement_timeout_ms)
        self._settings = settings or get_settings()
        self._config_store = config_store or EmbeddingConfigStore(self._settings)
        self._injected_embedding_client = embedding_client
        self._embed_state: _CachedEmbeddingState | None = None

    def invalidate_embedding_cache(self) -> None:
        self._embed_state = None

    def _timeout_sql(self) -> str:
        return f"SET LOCAL statement_timeout = '{self._statement_timeout_ms}ms'"

    async def _get_embedding_state_async(self) -> _CachedEmbeddingState:
        now = time.monotonic()
        if (
            self._embed_state is not None
            and (now - self._embed_state.checked_at) < _EMBED_STATE_CACHE_TTL_SECONDS
        ):
            return self._embed_state

        if self._injected_embedding_client is not None:
            config = self._injected_embedding_client.config
        else:
            config = await self._config_store.get_async(
                self._pool, timeout_sql=self._timeout_sql()
            )

        active_dim = config.dimensions
        has_chunks = False
        if config.is_configured:
            try:
                async with self._pool.connection() as conn:
                    cur = await conn.execute(
                        _DETECT_MODEL_CHUNKS_SQL, (config.model_name,)
                    )
                    row = await cur.fetchone()
                    if row is not None and int(row[1]) > 0:
                        has_chunks = True
                        active_dim = int(row[0])
            except Exception:
                has_chunks = False

        client = self._injected_embedding_client
        if client is None and config.is_configured:
            if (
                self._embed_state is not None
                and self._embed_state.client is not None
                and self._embed_state.config == config
            ):
                client = self._embed_state.client
            else:
                client = ExternalEmbeddingClient(config)

        self._embed_state = _CachedEmbeddingState(
            config=config,
            active_dim=active_dim,
            has_chunks=has_chunks,
            client=client,
            checked_at=now,
        )
        return self._embed_state

    async def search(self, query: EvidenceQuery) -> EvidenceSearchResponse:
        t0 = time.perf_counter()
        requested_mode = query.search_mode
        effective_mode = SearchMode.LEXICAL
        query_vec_literal: str | None = None
        active_model = ""
        active_dim: int | None = None

        if query.q is not None and requested_mode != SearchMode.LEXICAL:
            state = await self._get_embedding_state_async()
            ready_for_vector = (
                state.config.is_configured
                and state.has_chunks
                and state.active_dim is not None
                and state.client is not None
            )
            if ready_for_vector and state.client is not None and state.active_dim is not None:
                try:
                    q_vec = await state.client.aembed_query(query.q)
                    if len(q_vec) == state.active_dim:
                        query_vec_literal = format_pgvector_literal(q_vec)
                        active_model = state.config.model_name
                        active_dim = state.active_dim
                        effective_mode = (
                            SearchMode.SEMANTIC
                            if requested_mode == SearchMode.SEMANTIC
                            else SearchMode.HYBRID
                        )
                    elif requested_mode == SearchMode.SEMANTIC:
                        raise SemanticSearchUnavailableError(
                            f"Query embedding dimension ({len(q_vec)}) does not match indexed chunks ({state.active_dim})."
                        )
                except ExternalEmbeddingError as exc:
                    if requested_mode == SearchMode.SEMANTIC:
                        raise SemanticSearchUnavailableError(str(exc)) from exc
                    logger.warning(
                        "Embedding query failed in %s mode; falling back to lexical search: %s",
                        requested_mode,
                        exc,
                    )
            elif requested_mode == SearchMode.SEMANTIC:
                if not state.config.is_configured:
                    raise SemanticSearchUnavailableError(
                        "Semantic search requires an external embedding provider. Configure URL, API Key, and Model Name at /settings or via `law-usa embedding configure`."
                    )
                raise SemanticSearchUnavailableError(
                    f"No indexed vector chunks found for model '{state.config.model_name}'. Run `law-usa embedding backfill` or trigger backfill from /settings."
                )

        if effective_mode in (SearchMode.SEMANTIC, SearchMode.HYBRID) and query_vec_literal and active_dim:
            sql, params = build_semantic_or_hybrid_query_sql(
                query,
                query_vector_literal=query_vec_literal,
                embedding_model=active_model,
                embedding_dim=active_dim,
                mode=effective_mode,
            )
            use_hnsw_iterative = True
        else:
            sql, params = build_search_query_sql(query)
            use_hnsw_iterative = False
            effective_mode = SearchMode.LEXICAL

        try:
            async with self._pool.connection() as conn:
                async with conn.transaction():
                    await conn.execute(self._timeout_sql())
                    if use_hnsw_iterative:
                        await conn.execute(
                            "SET LOCAL hnsw.iterative_scan = 'relaxed_order'"
                        )
                    cur = await conn.execute(sql, params)
                    rows = await cur.fetchall()
        except psycopg.errors.QueryCanceled as exc:
            raise RetrievalTimeoutError(
                f"Evidence search exceeded {self._statement_timeout_ms}ms statement_timeout"
            ) from exc

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        items = [_row_to_evidence_item(row) for row in rows]
        return EvidenceSearchResponse(
            items=items,
            count=len(items),
            limit=query.limit,
            offset=query.offset,
            elapsed_ms=round(elapsed_ms, 3),
            query=query,
            effective_search_mode=str(effective_mode),
        )

    async def lookup_by_citation(
        self,
        citation: str,
        jurisdiction: str | None = None,
        limit: int = 10,
        *,
        include_full_text: bool = False,
    ) -> list[EvidenceItem]:
        sql, params = build_citation_lookup_sql(
            citation,
            jurisdiction=jurisdiction,
            limit=limit,
            include_full_text=include_full_text,
        )
        try:
            async with self._pool.connection() as conn:
                async with conn.transaction():
                    await conn.execute(self._timeout_sql())
                    cur = await conn.execute(sql, params)
                    rows = await cur.fetchall()
        except psycopg.errors.QueryCanceled as exc:
            raise RetrievalTimeoutError(
                f"Citation lookup exceeded {self._statement_timeout_ms}ms statement_timeout"
            ) from exc
        return [_row_to_evidence_item(row) for row in rows]

    async def get_document(self, document_id: int) -> EvidenceItem | None:
        try:
            async with self._pool.connection() as conn:
                async with conn.transaction():
                    await conn.execute(self._timeout_sql())
                    cur = await conn.execute(
                        _GET_DOCUMENT_SQL, {"document_id": int(document_id)}
                    )
                    row = await cur.fetchone()
        except psycopg.errors.QueryCanceled as exc:
            raise RetrievalTimeoutError(
                f"Document lookup exceeded {self._statement_timeout_ms}ms statement_timeout"
            ) from exc
        return _row_to_evidence_item(row) if row is not None else None

    async def get_coverage_stats(self) -> CoverageStats:
        try:
            async with self._pool.connection() as conn:
                async with conn.transaction():
                    await conn.execute(self._timeout_sql())
                    doc_type_rows = await (
                        await conn.execute(_STATS_BY_DOC_TYPE_SQL)
                    ).fetchall()
                    doc_subtype_rows = await (
                        await conn.execute(_STATS_BY_DOC_SUBTYPE_SQL)
                    ).fetchall()
                    jurisdiction_rows = await (
                        await conn.execute(_STATS_BY_JURISDICTION_SQL)
                    ).fetchall()
                    run_rows = await (
                        await conn.execute(_STATS_LATEST_RUNS_SQL)
                    ).fetchall()
        except psycopg.errors.QueryCanceled as exc:
            raise RetrievalTimeoutError(
                f"Coverage stats exceeded {self._statement_timeout_ms}ms statement_timeout"
            ) from exc
        return _build_coverage_stats(
            doc_type_rows, doc_subtype_rows, jurisdiction_rows, run_rows
        )
