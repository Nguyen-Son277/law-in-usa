from __future__ import annotations

from datetime import date
from typing import Any
from uuid import UUID

import httpx
import pytest
import respx

from law_usa.agents.coordinator import CollectionCoordinator, CoordinatorReport
from law_usa.agents.rate_limiter import DomainLimitConfig, DomainRateLimiter
from law_usa.agents.state_registry import STATE_REGISTRY, resolve_states
from law_usa.config import Settings
from law_usa.db.repository import Checkpoint, UpsertStats
from law_usa.models import US_STATE_CODES, NormalizedLegalDocument
from law_usa.sources.http_client import ResilientHttpClient


class InMemoryAsyncRepository:
    """In-memory mock of AsyncLegalDocumentRepository for unit testing coordinator."""

    def __init__(self) -> None:
        self.docs: dict[tuple[str, str, str], NormalizedLegalDocument] = {}
        self.runs: dict[UUID, dict[str, Any]] = {}
        self.checkpoints: dict[str, Checkpoint] = {}

    async def upsert_batch(self, docs: list[NormalizedLegalDocument]) -> UpsertStats:
        inserted = 0
        updated = 0
        unchanged = 0
        deduped: dict[tuple[str, str, str], NormalizedLegalDocument] = {}
        for d in docs:
            deduped[(d.jurisdiction, str(d.doc_type), d.canonical_id)] = d
        for key, doc in deduped.items():
            existing = self.docs.get(key)
            if existing is None:
                self.docs[key] = doc
                inserted += 1
            elif existing.content_hash != doc.content_hash:
                self.docs[key] = doc
                updated += 1
            else:
                unchanged += 1
        return UpsertStats(inserted=inserted, updated=updated, unchanged=unchanged)

    async def create_run(self, run_id: UUID, scope: dict[str, Any]) -> None:
        self.runs[run_id] = {"status": "running", "scope": scope}

    async def finish_run(
        self,
        run_id: UUID,
        status: str,
        stats: dict[str, Any],
        errors: list[dict[str, Any]],
    ) -> None:
        self.runs[run_id].update(
            {"status": status, "stats": stats, "errors": errors}
        )

    async def get_checkpoint(self, source_key: str) -> Checkpoint | None:
        return self.checkpoints.get(source_key)

    async def save_checkpoint(self, checkpoint: Checkpoint) -> None:
        self.checkpoints[checkpoint.source_key] = checkpoint


def _fast_limiter() -> DomainRateLimiter:
    fast = DomainLimitConfig(1000.0, 1000.0, 20)
    return DomainRateLimiter(domain_limits={}, fallback_limit=fast)


def test_state_registry_covers_all_50_states() -> None:
    assert len(STATE_REGISTRY) == 50
    assert frozenset(STATE_REGISTRY.keys()) == US_STATE_CODES
    assert len(resolve_states(None)) == 50
    assert len(resolve_states(["ALL"])) == 50
    assert [s.code for s in resolve_states(["us-ca", "NY"])] == ["CA", "NY"]


@respx.mock
async def test_coordinator_states_scope_partial_failure_and_idempotency() -> None:
    # OpenUSLaw index has no files for CA/WY here; CA succeeds via Cornell + Public.Law;
    # WY returns 500 on Cornell and has no OpenUSLaw/StateStatute records -> partial failure isolation
    respx.get("https://oss-data-us.vaquill.ai/index.json").mock(
        return_value=httpx.Response(200, json={"files": []})
    )
    respx.get("https://www.law.cornell.edu/regulations/california").mock(
        return_value=httpx.Response(
            200,
            text='<html><body><ul class="toc"><li><a href="/regulations/california/1-CCR-1">§ 1</a></li></ul></body></html>',
        )
    )
    respx.get("https://www.law.cornell.edu/regulations/california/1-CCR-1").mock(
        return_value=httpx.Response(
            200,
            text="""<html><body>
              <h1>Cal. Code Regs. Tit. 1, § 1 - Definitions</h1>
              <div class="statereg-text"><p>These definitions apply across California Office of Administrative Law regulations for state agencies.</p></div>
              <div class="statereg-notes"><div class="statereg-note">Operative 07/25/1990.</div></div>
            </body></html>""",
        )
    )
    respx.get("https://california.public.law/codes").mock(
        return_value=httpx.Response(
            200,
            text='<html><body><a href="/codes/civil_code_section_1">Section 1</a></body></html>',
        )
    )
    respx.get("https://california.public.law/codes/civil_code_section_1").mock(
        return_value=httpx.Response(
            200,
            text='<html><body><h1>Civil Code section 1</h1><section class="non-meta">This Act shall be known as The Civil Code of the State of California and covers persons and property.</section><p>Verified: Dec. 10, 2026</p></body></html>',
        )
    )
    # WY Cornell returns 500 on all retries -> isolated error recorded, CA still saved
    respx.get("https://www.law.cornell.edu/regulations/wyoming").mock(
        return_value=httpx.Response(500)
    )

    repo = InMemoryAsyncRepository()
    async with ResilientHttpClient(
        rate_limiter=_fast_limiter(), max_retries=0
    ) as client:
        coord = CollectionCoordinator(
            settings=Settings(),
            repository=repo,  # type: ignore[arg-type]
            http_client=client,
            rate_limiter=_fast_limiter(),
        )
        report1: CoordinatorReport = await coord.run(
            scope="states",
            states=["CA", "WY"],
            limit_per_source=1,
        )
        assert report1.status == "partial"
        assert report1.total_validated == 2
        assert len(report1.errors) == 1
        assert report1.errors[0]["jurisdiction"] == "US-WY"
        assert report1.inserted == 2
        assert report1.updated == 0
        assert report1.unchanged == 0
        assert "state:CA" in repo.checkpoints
        assert "agent:StateLawAgent" in repo.checkpoints

        # Second run over identical data -> 0 inserted, 2 unchanged (idempotent)
        report2 = await coord.run(
            scope="states",
            states=["CA", "WY"],
            limit_per_source=1,
        )
        assert report2.inserted == 0
        assert report2.updated == 0
        assert report2.unchanged == 2


@respx.mock
async def test_coordinator_all_scope_and_invalid_scope() -> None:
    # Minimal stubs for federal, state, and case endpoints
    respx.get("https://www.ecfr.gov/api/versioner/v1/titles.json").mock(
        return_value=httpx.Response(200, json={"titles": []})
    )
    respx.get("https://www.federalregister.gov/api/v1/documents.json").mock(
        return_value=httpx.Response(
            200,
            json={
                "results": [
                    {
                        "document_number": "2026-99999",
                        "title": "Test Rule",
                        "publication_date": "2026-12-01",
                    }
                ]
            },
        )
    )
    respx.get("https://www.federalregister.gov/api/v1/documents/2026-99999.json").mock(
        return_value=httpx.Response(
            200,
            json={
                "document_number": "2026-99999",
                "citation": "91 FR 99999",
                "title": "Test Rule",
                "publication_date": "2026-12-01",
                "abstract": "Test federal register rule abstract content.",
            },
        )
    )
    respx.get("https://www.govinfo.gov/sitemap/USCODE_sitemap_index.xml").mock(
        return_value=httpx.Response(200, text="<sitemapindex/>")
    )
    respx.get("https://www.govinfo.gov/rss/plaw.xml").mock(
        return_value=httpx.Response(200, text="<rss><channel/></rss>")
    )
    respx.get("https://www.govinfo.gov/sitemap/PLAW_sitemap_index.xml").mock(
        return_value=httpx.Response(200, text="<sitemapindex/>")
    )
    respx.get("https://www.govinfo.gov/sitemap/USCOURTS_sitemap_index.xml").mock(
        return_value=httpx.Response(200, text="<sitemapindex/>")
    )
    respx.get("https://www.supremecourt.gov/opinions/slipopinion/25").mock(
        return_value=httpx.Response(
            200,
            text="""<html><body><table>
              <tr><td>1</td><td>9/25/26</td><td>26-1</td><td>Alpha v. Beta</td><td>CJ</td><td>609 U.S. 1</td></tr>
            </table></body></html>""",
        )
    )
    respx.get("https://www.supremecourt.gov/opinions/slipopinion/24").mock(
        return_value=httpx.Response(200, text="<html><body><table></table></body></html>")
    )
    respx.get("https://www.law.cornell.edu/regulations/wyoming").mock(
        return_value=httpx.Response(
            200,
            text="""<html><body>
              <h1>061-1 Wyo. Code R. §§ 1-1 - Authority</h1>
              <div class="statereg-text"><p>These rules are adopted under Wyoming administrative authority to regulate licensing and practice.</p></div>
              <div class="statereg-notes"><div class="statereg-note">Amended, Eff. 10/28/2019.</div></div>
            </body></html>""",
        )
    )
    respx.get("https://oss-data-us.vaquill.ai/index.json").mock(
        return_value=httpx.Response(200, json={"files": []})
    )

    repo = InMemoryAsyncRepository()
    async with ResilientHttpClient(rate_limiter=_fast_limiter(), max_retries=0) as client:
        coord = CollectionCoordinator(
            settings=Settings(),
            repository=repo,  # type: ignore[arg-type]
            http_client=client,
            rate_limiter=_fast_limiter(),
        )
        with pytest.raises(ValueError, match="Invalid scope"):
            await coord.run(scope="bogus")

        report = await coord.run(
            scope="all",
            states=["WY"],
            limit_per_source=1,
            since_date=date(2000, 1, 1),
        )

    assert report.status == "completed"
    assert report.inserted == 3
    assert {r.agent_name for r in report.agent_reports} == {
        "FederalLawAgent",
        "StateLawAgent",
        "CaseLawAgent",
    }
    assert repo.runs[report.run_id]["status"] == "completed"
