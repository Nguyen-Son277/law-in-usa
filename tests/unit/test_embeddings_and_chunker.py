from __future__ import annotations

import httpx
import pytest
import respx

from law_usa.embeddings.chunker import chunk_legal_document
from law_usa.embeddings.client import ExternalEmbeddingClient, ExternalEmbeddingError
from law_usa.embeddings.config_store import (
    EmbeddingConfigUpdate,
    EmbeddingProviderConfig,
    mask_api_key,
    normalize_embedding_endpoint_url,
)
from law_usa.embeddings.indexer import (
    format_pgvector_literal,
    hnsw_index_name,
    vector_cast_type,
    vector_ops_class,
)
from law_usa.retrieval.retriever import (
    EvidenceQuery,
    SearchMode,
    build_semantic_or_hybrid_query_sql,
)


def test_normalize_url_and_mask_api_key() -> None:
    assert (
        normalize_embedding_endpoint_url("https://api.openai.com/v1")
        == "https://api.openai.com/v1/embeddings"
    )
    assert (
        normalize_embedding_endpoint_url("https://api.openai.com/v1/")
        == "https://api.openai.com/v1/embeddings"
    )
    assert (
        normalize_embedding_endpoint_url("https://custom.host/v1/embeddings")
        == "https://custom.host/v1/embeddings"
    )
    with pytest.raises(ValueError):
        normalize_embedding_endpoint_url("ftp://invalid.host/v1")

    assert mask_api_key("") == ""
    assert mask_api_key("short") == "****"
    assert mask_api_key("sk-proj-1234567890abcd") == "sk-p...abcd"

    upd = EmbeddingConfigUpdate(
        api_base_url="https://api.openai.com/v1/",
        api_key="  sk-test-key-123456 ",
        model_name="text-embedding-3-small",
    )
    assert upd.api_base_url == "https://api.openai.com/v1"
    assert upd.api_key == "sk-test-key-123456"


def test_chunk_legal_document_paragraphs_overlap_and_header() -> None:
    paragraphs = [
        f"Section {i}. Every person under state or federal jurisdiction shall comply with constitutional due process requirements and statutory notice provisions."
        for i in range(1, 25)
    ]
    body = "\n\n".join(paragraphs)
    chunks = chunk_legal_document(
        jurisdiction="US-FED",
        citation="42 U.S.C. § 1983",
        title="Civil action for deprivation of rights",
        content_text=body,
        max_chars=700,
        overlap_chars=150,
    )
    assert len(chunks) >= 3
    for idx, ch in enumerate(chunks):
        assert ch.chunk_index == idx
        assert ch.chunk_text.startswith("[US-FED | 42 U.S.C. § 1983]")
        assert ch.char_end >= ch.char_start
    # Consecutive chunks overlap in character offsets
    assert chunks[1].char_start < chunks[0].char_end


def test_vector_cast_and_hybrid_sql_vector_vs_halfvec() -> None:
    assert vector_cast_type(384) == "vector(384)"
    assert vector_ops_class(384) == "vector_cosine_ops"
    assert vector_cast_type(1536) == "vector(1536)"
    assert vector_cast_type(3072) == "halfvec(3072)"
    assert vector_ops_class(3072) == "halfvec_cosine_ops"
    assert hnsw_index_name("text-embedding-3-small", 1536).startswith("idx_chunks_hnsw_")

    q = EvidenceQuery(q="due process rights", search_mode=SearchMode.HYBRID, limit=10)
    vec_lit = format_pgvector_literal([0.1] * 384)
    sql_small, params_small = build_semantic_or_hybrid_query_sql(
        q,
        query_vector_literal=vec_lit,
        embedding_model="text-embedding-3-small",
        embedding_dim=384,
        mode=SearchMode.HYBRID,
    )
    assert "embedding::vector(384)" in sql_small
    assert "FULL OUTER JOIN semantic_ranked" in sql_small
    assert params_small["rrf_k"] == 60

    sql_large, _ = build_semantic_or_hybrid_query_sql(
        q,
        query_vector_literal=format_pgvector_literal([0.05] * 3072),
        embedding_model="gemini-embedding-001",
        embedding_dim=3072,
        mode=SearchMode.SEMANTIC,
    )
    assert "embedding::halfvec(3072)" in sql_large
    assert "embedding_dim = 3072" in sql_large


@respx.mock
async def test_external_embedding_client_retries_dimensions_fallback_and_cache() -> None:
    endpoint = "https://embed.example.com/v1/embeddings"
    calls = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        assert request.headers.get("Authorization") == "Bearer sk-test-123456"
        if calls == 1:
            return httpx.Response(429, headers={"Retry-After": "0.01"}, text="rate limited")
        if calls == 2:
            # Simulate a provider rejecting explicit dimensions field
            return httpx.Response(400, text="unknown field: dimensions")
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": 1, "embedding": [0.0, 1.0, 0.0, 0.0]},
                    {"index": 0, "embedding": [1.0, 0.0, 0.0, 0.0]},
                ]
            },
        )

    respx.post(endpoint).mock(side_effect=_handler)

    cfg = EmbeddingProviderConfig(
        api_base_url="https://embed.example.com/v1",
        api_key="sk-test-123456",
        model_name="custom-embed-v1",
        dimensions=128,
        batch_size=8,
        source="database",
    )
    client = ExternalEmbeddingClient(cfg, max_retries=3)
    vecs = await client.aembed_texts(["first text", "second text"])
    # Sorted by returned index (0 then 1)
    assert vecs == [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]
    assert calls == 3

    # Query LRU cache avoids duplicate HTTP call for identical query
    respx.post(endpoint).mock(
        return_value=httpx.Response(
            200,
            json={"data": [{"index": 0, "embedding": [0.25, 0.75, 0.0, 0.0]}]},
        )
    )
    q1 = await client.aembed_query("civil rights")
    q2 = await client.aembed_query("civil   rights")
    assert q1 == q2 == [0.25, 0.75, 0.0, 0.0]

    # Connection probe failure returns structured error
    respx.post(endpoint).mock(return_value=httpx.Response(401, text="invalid api key"))
    test_res = await client.atest_connection()
    assert test_res.ok is False
    assert test_res.error and "401" in test_res.error

    # Unconfigured client raises clean ExternalEmbeddingError
    unconf = ExternalEmbeddingClient(EmbeddingProviderConfig())
    with pytest.raises(ExternalEmbeddingError):
        await unconf.aembed_texts(["hello"])
