-- Enable pgvector extension and create chunk vector storage, embedding provider config, and job tracking.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS legal_document_chunks (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    document_id BIGINT NOT NULL REFERENCES legal_documents(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL CHECK (chunk_index >= 0),
    chunk_text TEXT NOT NULL CHECK (length(trim(chunk_text)) > 0),
    char_start INTEGER NOT NULL CHECK (char_start >= 0),
    char_end INTEGER NOT NULL CHECK (char_end >= char_start),
    content_hash CHAR(64) NOT NULL,
    embedding_model VARCHAR(128) NOT NULL,
    embedding_dim INTEGER NOT NULL CHECK (embedding_dim BETWEEN 64 AND 4000),
    embedding vector NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT uq_legal_doc_chunks_doc_model_idx UNIQUE (document_id, embedding_model, chunk_index)
);

CREATE INDEX IF NOT EXISTS idx_legal_doc_chunks_doc_model_hash
    ON legal_document_chunks (document_id, embedding_model, content_hash);

CREATE INDEX IF NOT EXISTS idx_legal_doc_chunks_model_dim
    ON legal_document_chunks (embedding_model, embedding_dim);

CREATE INDEX IF NOT EXISTS idx_legal_doc_chunks_doc_id
    ON legal_document_chunks (document_id);

CREATE TABLE IF NOT EXISTS embedding_config (
    id SMALLINT PRIMARY KEY DEFAULT 1 CHECK (id = 1),
    api_base_url TEXT NOT NULL DEFAULT '',
    api_key TEXT NOT NULL DEFAULT '',
    model_name VARCHAR(128) NOT NULL DEFAULT '',
    dimensions INTEGER CHECK (dimensions IS NULL OR (dimensions BETWEEN 64 AND 4000)),
    batch_size INTEGER NOT NULL DEFAULT 32 CHECK (batch_size BETWEEN 1 AND 256),
    timeout_seconds DOUBLE PRECISION NOT NULL DEFAULT 60.0 CHECK (timeout_seconds > 0),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS embedding_jobs (
    job_id UUID PRIMARY KEY,
    started_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    finished_at TIMESTAMPTZ,
    status VARCHAR(24) NOT NULL CHECK (status IN ('running', 'completed', 'partial', 'failed')),
    model_name VARCHAR(128) NOT NULL,
    embedding_dim INTEGER,
    docs_processed INTEGER NOT NULL DEFAULT 0,
    chunks_upserted INTEGER NOT NULL DEFAULT 0,
    errors JSONB NOT NULL DEFAULT '[]'::jsonb
);
