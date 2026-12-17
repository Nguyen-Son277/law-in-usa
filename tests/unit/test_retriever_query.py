from __future__ import annotations

import sys
import types
from contextlib import contextmanager
from datetime import date
from typing import Any
from unittest.mock import MagicMock

import psycopg.errors
import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from law_usa.cli import app as cli_app
from law_usa.models import DocType
from law_usa.retrieval.retriever import (
    EvidenceQuery,
    LegalEvidenceRetriever,
    RetrievalTimeoutError,
    build_citation_lookup_sql,
    build_search_query_sql,
)


def test_evidence_query_validation_and_normalization() -> None:
    q = EvidenceQuery(
        q="   civil\x00   rights  ",
        citation="  42 U.S.C.\x00 § 1983  ",
        jurisdictions=["us-ca", "US-FED", "us-ca"],
        doc_types=[DocType.FEDERAL_LAW, "case"],
        date_from=date(2024, 1, 1),
        date_to=date(2025, 12, 31),
        limit=25,
        offset=5,
    )
    assert q.q == "civil rights"
    assert q.citation == "42 U.S.C. § 1983"
    assert q.jurisdictions == ["US-CA", "US-FED"]
    assert q.doc_types == [DocType.FEDERAL_LAW, DocType.CASE]

    # Whitespace-only q / citation collapse to None
    q_blank = EvidenceQuery(q="   \t\n ", citation="   ")
    assert q_blank.q is None
    assert q_blank.citation is None

    # Invalid jurisdiction rejected
    with pytest.raises(ValidationError):
        EvidenceQuery(jurisdictions=["US-ZZ"])

    # Invalid date range rejected
    with pytest.raises(ValidationError):
        EvidenceQuery(date_from=date(2026, 1, 1), date_to=date(2025, 1, 1))

    # Limit bounds enforced
    with pytest.raises(ValidationError):
        EvidenceQuery(limit=101)
    with pytest.raises(ValidationError):
        EvidenceQuery(limit=0)


def test_build_search_sql_two_stage_cte_with_q() -> None:
    malicious_q = "rights'; DROP TABLE legal_documents; --"
    query = EvidenceQuery(
        q=malicious_q,
        jurisdictions=["US-FED", "US-CA"],
        doc_types=[DocType.FEDERAL_LAW, DocType.CASE],
        date_from=date(2020, 1, 1),
        date_to=date(2026, 1, 1),
        citation="42 U.S.C. § 1983",
        limit=15,
        offset=5,
        include_full_text=False,
    )
    sql, params = build_search_query_sql(query)

    # Parameter safety: raw user string must not appear in SQL text
    assert "DROP TABLE" not in sql
    assert params["q"] == malicious_q
    assert params["citation"] == "42 U.S.C. § 1983"
    assert params["jurisdictions"] == ["US-FED", "US-CA"]
    assert params["doc_types"] == ["federal_law", "case"]
    assert params["limit"] == 15
    assert params["offset"] == 5

    # Two-stage CTE structure & index-backed predicates
    assert sql.startswith("WITH ranked AS (")
    assert "LIMIT %(limit)s OFFSET %(offset)s" in sql.split("SELECT\n    d.id AS evidence_id")[0]
    assert "search_vector @@ websearch_to_tsquery('english', %(q)s)" in sql
    assert "citation %% %(q)s" in sql
    assert "docket_number %% %(q)s" in sql
    assert "title %% %(q)s" in sql
    assert "citations_referenced @> ARRAY[%(citation)s]::text[]" in sql
    assert "= ANY(citations_referenced)" not in sql
    assert "ts_headline(" in sql
    assert "left(d.content_text, 20000)" in sql
    assert "NULL::text AS full_text" in sql
    assert "CASE WHEN date_precision = 'estimated' THEN 0.1 ELSE 1.0 END" in sql

    # Never bare similarity(...) > threshold in WHERE
    where_section = sql.split("WHERE ")[1].split("ORDER BY ")[0]
    assert "similarity(" not in where_section


def test_build_search_sql_without_q_and_with_full_text() -> None:
    query = EvidenceQuery(q=None, include_full_text=True, limit=10)
    sql, params = build_search_query_sql(query)

    assert "q" not in params
    assert "0.0::double precision" in sql
    assert "ts_headline(" not in sql
    assert "websearch_to_tsquery" not in sql
    assert "left(CASE WHEN d.summary <> '' THEN d.summary ELSE d.content_text END, 400) AS snippet" in sql
    assert "d.content_text AS full_text" in sql


def test_build_citation_lookup_sql_and_validation() -> None:
    sql, params = build_citation_lookup_sql("609 U.S. 1106", jurisdiction="us-fed", limit=5)
    assert params == {"citation": "609 U.S. 1106", "limit": 5, "jurisdiction": "US-FED"}
    assert "upper(canonical_id) = upper(%(citation)s)" in sql
    assert "lower(citation) = lower(%(citation)s)" in sql
    assert "citations_referenced @> ARRAY[%(citation)s]::text[]" in sql
    assert "= ANY(citations_referenced)" not in sql
    assert "citation %% %(citation)s" in sql
    assert "docket_number %% %(citation)s" in sql
    assert "jurisdiction = %(jurisdiction)s" in sql

    with pytest.raises(ValueError):
        build_citation_lookup_sql("   ")
    with pytest.raises(ValueError):
        build_citation_lookup_sql("42 U.S.C. § 1983", limit=0)
    with pytest.raises(ValueError):
        build_citation_lookup_sql("42 U.S.C. § 1983", jurisdiction="US-XX")


def test_retriever_sets_local_timeout_and_maps_query_canceled() -> None:
    executed_sql: list[str] = []

    class _FakeConn:
        @contextmanager
        def transaction(self) -> Any:
            yield

        def execute(self, sql: str, params: Any = None) -> Any:
            executed_sql.append(sql)
            if "SET LOCAL statement_timeout" in sql:
                return MagicMock()
            raise psycopg.errors.QueryCanceled("canceling statement due to statement timeout")

    class _FakePool:
        @contextmanager
        def connection(self) -> Any:
            yield _FakeConn()

    retriever = LegalEvidenceRetriever(_FakePool(), statement_timeout_ms=400)  # type: ignore[arg-type]
    with pytest.raises(RetrievalTimeoutError):
        retriever.search(EvidenceQuery(q="civil rights"))

    assert executed_sql[0] == "SET LOCAL statement_timeout = '400ms'"


def test_cli_collect_delegates_to_coordinator(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    class _FakeCoordinator:
        def __init__(self, settings: Any) -> None:
            captured["settings"] = settings

        async def run(
            self,
            *,
            scope: str,
            states: list[str] | None,
            limit_per_source: int,
            since_date: date | None,
            resume_from_checkpoint: bool,
        ) -> dict[str, Any]:
            captured["run_args"] = {
                "scope": scope,
                "states": states,
                "limit_per_source": limit_per_source,
                "since_date": since_date,
                "resume_from_checkpoint": resume_from_checkpoint,
            }
            return {"status": "completed", "inserted": 3}

    fake_pkg = types.ModuleType("law_usa.agents")
    fake_mod = types.ModuleType("law_usa.agents.coordinator")
    fake_mod.CollectionCoordinator = _FakeCoordinator  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "law_usa.agents", fake_pkg)
    monkeypatch.setitem(sys.modules, "law_usa.agents.coordinator", fake_mod)

    runner = CliRunner()
    result = runner.invoke(
        cli_app,
        [
            "collect",
            "--scope",
            "states",
            "--states",
            "CA,NY",
            "--limit-per-source",
            "3",
            "--since",
            "2025-02-01",
            "--no-resume",
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    assert captured["run_args"] == {
        "scope": "states",
        "states": ["CA", "NY"],
        "limit_per_source": 3,
        "since_date": date(2025, 2, 1),
        "resume_from_checkpoint": False,
    }
    assert '"status": "completed"' in result.output

    # Invalid scope fails cleanly
    bad_result = runner.invoke(cli_app, ["collect", "--scope", "invalid"])
    assert bad_result.exit_code != 0
