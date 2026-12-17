-- Functional and composite B-tree indexes for citation lookup and doc_type recency queries.

CREATE INDEX IF NOT EXISTS idx_legal_docs_canonical_upper
    ON legal_documents (upper(canonical_id));

CREATE INDEX IF NOT EXISTS idx_legal_docs_citation_lower
    ON legal_documents (lower(citation));

CREATE INDEX IF NOT EXISTS idx_legal_docs_docket_lower
    ON legal_documents (lower(docket_number))
    WHERE docket_number IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_legal_docs_doctype_date_desc
    ON legal_documents (doc_type, effective_or_decision_date DESC);
