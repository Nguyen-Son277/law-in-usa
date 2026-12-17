-- Singleton Firecrawl instant legal web search configuration (editable from /settings without redeploy).

CREATE TABLE IF NOT EXISTS firecrawl_config (
    id SMALLINT PRIMARY KEY DEFAULT 1 CHECK (id = 1),
    enabled BOOLEAN NOT NULL DEFAULT TRUE,
    api_base_url TEXT NOT NULL DEFAULT 'https://api.firecrawl.dev',
    api_key TEXT NOT NULL DEFAULT '',
    allowed_domains TEXT[] NOT NULL DEFAULT '{}',
    max_results INTEGER NOT NULL DEFAULT 3 CHECK (max_results BETWEEN 1 AND 10),
    timeout_seconds DOUBLE PRECISION NOT NULL DEFAULT 20.0 CHECK (timeout_seconds > 0),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Supports the prioritized embedding backfill (federal_law -> case -> state_law, newest first).
CREATE INDEX IF NOT EXISTS idx_legal_documents_backfill_priority
    ON legal_documents (
        (CASE doc_type WHEN 'federal_law' THEN 0 WHEN 'case' THEN 1 ELSE 2 END),
        effective_or_decision_date DESC,
        id
    );
