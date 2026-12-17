-- Initial PostgreSQL schema for US federal laws, 50-state laws, and recent cases.

CREATE EXTENSION IF NOT EXISTS pg_trgm;

CREATE TABLE IF NOT EXISTS schema_migrations (
    version VARCHAR(64) PRIMARY KEY,
    applied_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS legal_documents (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    jurisdiction VARCHAR(16) NOT NULL CHECK (jurisdiction ~ '^US-(FED|[A-Z]{2})$'),
    doc_type VARCHAR(32) NOT NULL CHECK (doc_type IN ('federal_law', 'state_law', 'case')),
    doc_subtype VARCHAR(48) NOT NULL,
    canonical_id VARCHAR(256) NOT NULL,
    citation VARCHAR(256) NOT NULL CHECK (length(trim(citation)) > 0),
    docket_number VARCHAR(128),
    title TEXT NOT NULL CHECK (length(trim(title)) > 0),
    effective_or_decision_date DATE NOT NULL,
    date_precision VARCHAR(16) NOT NULL DEFAULT 'day' CHECK (date_precision IN ('day', 'month', 'year', 'estimated')),
    source_name VARCHAR(64) NOT NULL,
    source_url TEXT NOT NULL CHECK (source_url ~ '^https?://'),
    court_or_agency TEXT,
    parties JSONB NOT NULL DEFAULT '[]'::jsonb,
    summary TEXT NOT NULL DEFAULT '',
    content_text TEXT NOT NULL CHECK (length(trim(content_text)) > 0),
    citations_referenced TEXT[] NOT NULL DEFAULT '{}',
    raw_metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    content_hash CHAR(64) NOT NULL,
    search_vector TSVECTOR GENERATED ALWAYS AS (
        setweight(to_tsvector('english', coalesce(citation, '') || ' ' || coalesce(docket_number, '')), 'A')
        || setweight(to_tsvector('english', coalesce(title, '')), 'B')
        || setweight(to_tsvector('english', coalesce(summary, '')), 'C')
        || setweight(to_tsvector('english', left(content_text, 200000)), 'D')
    ) STORED,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT uq_legal_documents_identity UNIQUE (jurisdiction, doc_type, canonical_id)
);

CREATE INDEX IF NOT EXISTS idx_legal_docs_search_gin
    ON legal_documents USING GIN (search_vector);

CREATE INDEX IF NOT EXISTS idx_legal_docs_citation_trgm
    ON legal_documents USING GIN (citation gin_trgm_ops);

CREATE INDEX IF NOT EXISTS idx_legal_docs_title_trgm
    ON legal_documents USING GIN (title gin_trgm_ops);

CREATE INDEX IF NOT EXISTS idx_legal_docs_docket_trgm
    ON legal_documents USING GIN (docket_number gin_trgm_ops)
    WHERE docket_number IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_legal_docs_jurisdiction_type_date
    ON legal_documents (jurisdiction, doc_type, effective_or_decision_date DESC);

CREATE INDEX IF NOT EXISTS idx_legal_docs_date_desc
    ON legal_documents (effective_or_decision_date DESC);

CREATE INDEX IF NOT EXISTS idx_legal_docs_citations_ref_gin
    ON legal_documents USING GIN (citations_referenced);

CREATE TABLE IF NOT EXISTS collection_runs (
    run_id UUID PRIMARY KEY,
    started_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    finished_at TIMESTAMPTZ,
    status VARCHAR(24) NOT NULL CHECK (status IN ('running', 'completed', 'partial', 'failed')),
    scope JSONB NOT NULL DEFAULT '{}'::jsonb,
    stats JSONB NOT NULL DEFAULT '{}'::jsonb,
    errors JSONB NOT NULL DEFAULT '[]'::jsonb
);

CREATE TABLE IF NOT EXISTS collection_checkpoints (
    source_key VARCHAR(128) PRIMARY KEY,
    cursor_value TEXT NOT NULL DEFAULT '',
    last_document_date DATE,
    records_ingested INTEGER NOT NULL DEFAULT 0,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
