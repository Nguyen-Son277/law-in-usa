from __future__ import annotations

import inspect
import io
import re
from collections.abc import Mapping
from datetime import date
from typing import Any
from urllib.parse import quote

import httpx
import pytest
import respx
from psycopg_pool import AsyncConnectionPool, ConnectionPool

from law_usa.db.repository import AsyncLegalDocumentRepository
from law_usa.models import US_STATE_CODES, DocType

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _make_minimal_pdf(text: str) -> bytes:
    """Build a valid single-page PDF containing extractable ASCII text."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n"
        ),
        (
            b"4 0 obj\n<< /Length "
            + str(len(stream)).encode("ascii")
            + b" >>\nstream\n"
            + stream
            + b"\nendstream\nendobj\n"
        ),
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    ]
    buf = io.BytesIO()
    buf.write(b"%PDF-1.4\n")
    offsets: list[int] = []
    for obj in objects:
        offsets.append(buf.tell())
        buf.write(obj)
    xref_pos = buf.tell()
    buf.write(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    buf.write(b"0000000000 65535 f \n")
    for off in offsets:
        buf.write(f"{off:010d} 00000 n \n".encode("ascii"))
    buf.write(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "ascii"
        )
    )
    return buf.getvalue()


def _install_mock_legal_sources(router: respx.MockRouter) -> None:
    """Register mocked HTTP responses for eCFR, Federal Register, GovInfo, states, and SCOTUS."""
    # 1. eCFR Versioner API
    router.get(re.compile(r"^https://www\.ecfr\.gov/api/versioner/v1/titles\.json.*$")).mock(
        return_value=httpx.Response(
            200,
            json={
                "titles": [
                    {
                        "number": 1,
                        "name": "General Provisions",
                        "latest_amended_on": "2025-02-01",
                        "latest_issue_date": "2025-02-15",
                        "up_to_date_as_of": "2025-02-15",
                        "reserved": False,
                    }
                ]
            },
        )
    )
    router.get(
        re.compile(r"^https://www\.ecfr\.gov/api/versioner/v1/structure/[^/]+/title-\d+\.json.*$")
    ).mock(
        return_value=httpx.Response(
            200,
            json={
                "type": "title",
                "identifier": "1",
                "label": "Title 1 - General Provisions",
                "children": [
                    {
                        "type": "chapter",
                        "identifier": "I",
                        "label": "Chapter I",
                        "children": [
                            {
                                "type": "part",
                                "identifier": "1",
                                "label": "Part 1 - Definitions and Scope",
                                "reserved": False,
                                "children": [],
                            }
                        ],
                    }
                ],
            },
        )
    )
    router.get(
        re.compile(r"^https://www\.ecfr\.gov/api/versioner/v1/full/[^/]+/title-\d+\.xml.*$")
    ).mock(
        return_value=httpx.Response(
            200,
            text=(
                '<?xml version="1.0" encoding="UTF-8"?>'
                "<ECFR>"
                '<DIV5 N="1" TYPE="PART">'
                "<HEAD>PART 1—DEFINITIONS AND SCOPE</HEAD>"
                '<DIV8 N="1.1" TYPE="SECTION">'
                "<HEAD>§ 1.1 Federal Register definitions and public notice.</HEAD>"
                "<P>As used in 1 C.F.R. § 1.1 and 5 U.S.C. § 552, agency notice rules apply to all executive departments issuing federal regulations.</P>"
                "</DIV8>"
                "</DIV5>"
                "</ECFR>"
            ),
            headers={"Content-Type": "application/xml"},
        )
    )

    # 2. Federal Register API v1 (list + detail + body HTML)
    router.get(re.compile(r"^https://www\.federalregister\.gov/api/v1/documents\.json.*$")).mock(
        return_value=httpx.Response(
            200,
            json={
                "count": 1,
                "results": [
                    {
                        "document_number": "2025-04567",
                        "title": "Federal Digital Privacy and Algorithmic Accountability Rule",
                        "type": "Rule",
                        "publication_date": "2025-02-18",
                        "html_url": "https://www.federalregister.gov/d/2025-04567",
                    }
                ],
            },
        )
    )
    router.get(
        re.compile(r"^https://www\.federalregister\.gov/api/v1/documents/2025-04567\.json.*$")
    ).mock(
        return_value=httpx.Response(
            200,
            json={
                "document_number": "2025-04567",
                "citation": "90 Fed. Reg. 12345",
                "title": "Federal Digital Privacy and Algorithmic Accountability Rule",
                "type": "Rule",
                "publication_date": "2025-02-18",
                "effective_on": "2025-03-20",
                "abstract": "Establishes consumer digital privacy safeguards for federal agencies.",
                "html_url": "https://www.federalregister.gov/documents/2025/02/18/2025-04567/privacy-rule",
                "body_html_url": "https://www.federalregister.gov/documents/full_text/html/2025/02/18/2025-04567.html",
                "agencies": [{"name": "Office of Management and Budget"}],
            },
        )
    )
    router.get(
        re.compile(r"^https://www\.federalregister\.gov/documents/full_text/html/.*$")
    ).mock(
        return_value=httpx.Response(
            200,
            text=(
                "<html><body><p>Pursuant to 5 U.S.C. § 552a and 17 C.F.R. § 240.10b-5, "
                "covered federal agencies shall implement verifiable consumer privacy controls "
                "and publish annual compliance assessments.</p></body></html>"
            ),
            headers={"Content-Type": "text/html"},
        )
    )

    # 3. GovInfo USCODE + PLAW (federal statutes & public laws)
    router.get(re.compile(r"^https://www\.govinfo\.gov/sitemap/USCODE_sitemap_index\.xml.*$")).mock(
        return_value=httpx.Response(
            200,
            text=(
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
                "<sitemap><loc>https://www.govinfo.gov/sitemap/USCODE_2023_sitemap.xml</loc>"
                "<lastmod>2025-01-15T00:00:00Z</lastmod></sitemap>"
                "</sitemapindex>"
            ),
            headers={"Content-Type": "application/xml"},
        )
    )
    router.get(re.compile(r"^https://www\.govinfo\.gov/sitemap/USCODE_2023_sitemap\.xml.*$")).mock(
        return_value=httpx.Response(
            200,
            text=(
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
                "<url><loc>https://www.govinfo.gov/app/details/USCODE-2023-title42</loc>"
                "<lastmod>2025-01-15T00:00:00Z</lastmod></url>"
                "</urlset>"
            ),
            headers={"Content-Type": "application/xml"},
        )
    )
    router.get(
        re.compile(r"^https://www\.govinfo\.gov/metadata/pkg/USCODE-2023-title42/mods\.xml.*$")
    ).mock(
        return_value=httpx.Response(
            200,
            text=(
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<mods xmlns="http://www.loc.gov/mods/v3">'
                "<titleInfo><title>Title 42 - The Public Health and Welfare</title></titleInfo>"
                "<originInfo><dateIssued>2024-01-03</dateIssued></originInfo>"
                "</mods>"
            ),
            headers={"Content-Type": "application/xml"},
        )
    )
    router.get(
        re.compile(
            r"^https://www\.govinfo\.gov/content/pkg/USCODE-2023-title42/html/USCODE-2023-title42\.htm.*$"
        )
    ).mock(
        return_value=httpx.Response(
            200,
            text=(
                "<html><body>"
                "<h3>§ 1983. Civil action for deprivation of rights</h3>"
                "<p>Every person who, under color of any statute, ordinance, regulation, custom, or usage, "
                "of any State or Territory or the District of Columbia, subjects, or causes to be subjected, "
                "any citizen of the United States or other person within the jurisdiction thereof to the "
                "deprivation of any rights, privileges, or immunities secured by the Constitution and laws, "
                "shall be liable to the party injured in an action at law, suit in equity, or other proper "
                "proceeding for redress under 42 U.S.C. § 1983.</p>"
                "</body></html>"
            ),
            headers={"Content-Type": "text/html"},
        )
    )

    router.get(re.compile(r"^https://www\.govinfo\.gov/sitemap/PLAW_sitemap_index\.xml.*$")).mock(
        return_value=httpx.Response(
            200,
            text=(
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
                "<sitemap><loc>https://www.govinfo.gov/sitemap/PLAW_2025_sitemap.xml</loc>"
                "<lastmod>2025-02-01T00:00:00Z</lastmod></sitemap>"
                "</sitemapindex>"
            ),
            headers={"Content-Type": "application/xml"},
        )
    )
    router.get(re.compile(r"^https://www\.govinfo\.gov/sitemap/PLAW_2025_sitemap\.xml.*$")).mock(
        return_value=httpx.Response(
            200,
            text=(
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
                "<url><loc>https://www.govinfo.gov/app/details/PLAW-118publ42</loc>"
                "<lastmod>2025-02-01T00:00:00Z</lastmod></url>"
                "</urlset>"
            ),
            headers={"Content-Type": "application/xml"},
        )
    )
    router.get(re.compile(r"^https://www\.govinfo\.gov/rss/plaw\.xml.*$")).mock(
        return_value=httpx.Response(
            200,
            text=(
                '<?xml version="1.0" encoding="UTF-8"?>'
                "<rss version=\"2.0\"><channel><title>Public Laws</title>"
                "<item><title>Pub. L. 118-42: Further Consolidated Appropriations Act</title>"
                "<link>https://www.govinfo.gov/app/details/PLAW-118publ42</link>"
                "<pubDate>Sat, 01 Feb 2025 00:00:00 GMT</pubDate></item>"
                "</channel></rss>"
            ),
            headers={"Content-Type": "application/xml"},
        )
    )
    router.get(
        re.compile(r"^https://www\.govinfo\.gov/metadata/pkg/PLAW-118publ42/mods\.xml.*$")
    ).mock(
        return_value=httpx.Response(
            200,
            text=(
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<mods xmlns="http://www.loc.gov/mods/v3">'
                "<titleInfo><title>Public Law 118-42 Federal Infrastructure Funding Act</title></titleInfo>"
                "<originInfo><dateIssued>2025-02-01</dateIssued></originInfo>"
                "<identifier type=\"public law\">Pub. L. 118-42</identifier>"
                "</mods>"
            ),
            headers={"Content-Type": "application/xml"},
        )
    )
    router.get(
        re.compile(r"^https://www\.govinfo\.gov/content/pkg/PLAW-118publ42/html/PLAW-118publ42\.htm.*$")
    ).mock(
        return_value=httpx.Response(
            200,
            text=(
                "<html><body><h1>Public Law 118-42</h1>"
                "<p>An Act making consolidated appropriations and modernizing federal agency "
                "civil rights enforcement under 42 U.S.C. § 1983 and Pub. L. 118-42.</p>"
                "</body></html>"
            ),
            headers={"Content-Type": "text/html"},
        )
    )

    # 4. State Laws: Cornell LII (regulations) + Public.Law / Onecle fallback
    state_fixtures = {
        "california": (
            "Cal. Code Regs. Tit. 1, § 100",
            "California Consumer Digital Privacy Regulation",
            "Every business operating in California shall provide clear notice before collecting personal data pursuant to Cal. Civ. Code § 1798.100.",
            "2025-01-20",
        ),
        "new-york": (
            "N.Y. Comp. Codes R. & Regs. tit. 10, § 50.1",
            "New York Public Health Reporting Standards",
            "Licensed facilities in New York shall submit timely compliance reports in accordance with N.Y. Pub. Health Law § 2803.",
            "2025-01-25",
        ),
        "texas": (
            "1 Tex. Admin. Code § 202.1",
            "Texas Information Security Standards",
            "Each Texas state agency shall maintain information security controls protecting citizen records under Tex. Gov't Code § 2054.519.",
            "2025-02-05",
        ),
    }

    for slug, (cite, title, body, eff_date) in state_fixtures.items():
        router.get(f"https://www.law.cornell.edu/regulations/{slug}").mock(
            return_value=httpx.Response(
                200,
                text=(
                    "<html><body>"
                    f"<h1>{slug.replace('-', ' ').title()} Regulations</h1>"
                    '<div class="toc"><ul>'
                    f'<li><a href="/regulations/{slug}/title-1/section-100">{cite}</a></li>'
                    "</ul></div></body></html>"
                ),
                headers={"Content-Type": "text/html", "Last-Modified": "Wed, 05 Feb 2025 12:00:00 GMT"},
            )
        )
        router.get(f"https://www.law.cornell.edu/regulations/{slug}/title-1/section-100").mock(
            return_value=httpx.Response(
                200,
                text=(
                    "<html><body>"
                    f'<h1 id="page-title">{cite} - {title}</h1>'
                    f'<div class="statereg-text"><p>{body}</p></div>'
                    f'<div class="notes"><p>History: Effective {eff_date}.</p></div>'
                    "</body></html>"
                ),
                headers={"Content-Type": "text/html", "Last-Modified": "Wed, 05 Feb 2025 12:00:00 GMT"},
            )
        )

    # Gracefully handle OpenUSLaw dataset index + Public.Law / Onecle for target states
    router.get(re.compile(r"^https://oss-data-us\.vaquill\.ai/.*$")).mock(
        return_value=httpx.Response(200, json={"files": []})
    )
    public_law_fixtures = {
        "california": (
            "https://california.public.law/codes",
            "Cal. Civ. Code § 1798.100 - California Consumer Privacy Act",
            "A consumer shall have the right to request that a business that collects personal information disclose the categories collected under Cal. Civ. Code § 1798.100.",
        ),
        "newyork": (
            "https://newyork.public.law/laws",
            "N.Y. Pub. Health Law § 2803 - Powers and Duties of Commissioner",
            "The commissioner shall have the power to inquire into the operation of hospitals and public health facilities under N.Y. Pub. Health Law § 2803.",
        ),
        "texas": (
            "https://texas.public.law/statutes",
            "Tex. Gov't Code § 2054.519 - State Cybersecurity Training",
            "Each state agency shall require employees to complete certified cybersecurity training programs pursuant to Tex. Gov't Code § 2054.519.",
        ),
    }
    for _state_host, (url, heading, body) in public_law_fixtures.items():
        router.get(re.compile(rf"^{re.escape(url)}.*$")).mock(
            return_value=httpx.Response(
                200,
                text=(
                    "<html><body>"
                    f"<h1>{heading}</h1>"
                    f'<section class="non-meta"><p>{body}</p></section>'
                    "</body></html>"
                ),
                headers={"Content-Type": "text/html", "Last-Modified": "Wed, 05 Feb 2025 12:00:00 GMT"},
            )
        )
    router.get(re.compile(r"^https://[^/]*public\.law/.*$")).mock(
        return_value=httpx.Response(200, text="<html><body><h1>Codes</h1></body></html>")
    )

    for oc_slug, heading, body in [
        (
            "california",
            "California Civil Code Section 1798.100 - Consumer Privacy",
            "California consumers retain statutory privacy rights regarding personal data collection and disclosure by covered businesses.",
        ),
        (
            "new-york",
            "New York Public Health Law Section 2803 - Facility Oversight",
            "New York health care facilities must comply with periodic state inspection and public reporting standards.",
        ),
        (
            "texas",
            "Texas Government Code Section 2054.519 - Cybersecurity Standards",
            "Texas state agencies must maintain cybersecurity governance and annual employee training certification.",
        ),
    ]:
        router.get(f"https://law.onecle.com/{oc_slug}/").mock(
            return_value=httpx.Response(
                200,
                text=(
                    "<html><body>"
                    f"<h1>{oc_slug.title()} Statutes</h1>"
                    f'<a href="/{oc_slug}/code/sec-1.html">Section 1</a>'
                    "</body></html>"
                ),
                headers={"Content-Type": "text/html"},
            )
        )
        router.get(f"https://law.onecle.com/{oc_slug}/code/sec-1.html").mock(
            return_value=httpx.Response(
                200,
                text=f"<html><body><h1>{heading}</h1><p>{body}</p></body></html>",
                headers={"Content-Type": "text/html", "Last-Modified": "Wed, 05 Feb 2025 12:00:00 GMT"},
            )
        )
    router.get(re.compile(r"^https://law\.onecle\.com/.*$")).mock(
        return_value=httpx.Response(200, text="<html><body><h1>Statutes</h1></body></html>")
    )

    # 5. Recent Cases: GovInfo USCOURTS + SCOTUS slip opinions
    router.get(re.compile(r"^https://www\.govinfo\.gov/sitemap/USCOURTS_sitemap_index\.xml.*$")).mock(
        return_value=httpx.Response(
            200,
            text=(
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
                "<sitemap><loc>https://www.govinfo.gov/sitemap/USCOURTS-ca9_2026_sitemap.xml</loc>"
                "<lastmod>2026-02-20T12:00:00Z</lastmod></sitemap>"
                "</sitemapindex>"
            ),
            headers={"Content-Type": "application/xml"},
        )
    )
    router.get(
        re.compile(r"^https://www\.govinfo\.gov/sitemap/USCOURTS-ca9_2026_sitemap\.xml.*$")
    ).mock(
        return_value=httpx.Response(
            200,
            text=(
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
                "<url><loc>https://www.govinfo.gov/app/details/USCOURTS-ca9-25-12345</loc>"
                "<lastmod>2026-02-20T12:00:00Z</lastmod></url>"
                "</urlset>"
            ),
            headers={"Content-Type": "application/xml"},
        )
    )
    router.get(
        re.compile(r"^https://www\.govinfo\.gov/metadata/pkg/USCOURTS-ca9-25-12345/mods\.xml.*$")
    ).mock(
        return_value=httpx.Response(
            200,
            text=(
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<mods xmlns="http://www.loc.gov/mods/v3">'
                "<titleInfo><title>Jane Doe v. Pacific Tech Corp.</title></titleInfo>"
                "<originInfo><dateIssued>2026-02-20</dateIssued></originInfo>"
                "<extension>"
                "<caseNumber>25-12345</caseNumber>"
                "<courtName>United States Court of Appeals for the Ninth Circuit</courtName>"
                '<party firstName="Jane" lastName="Doe" role="Plaintiff"/>'
                '<party fullName="Pacific Tech Corp." role="Defendant"/>'
                "<docketText>Opinion affirming judgment on digital privacy and civil rights claims under 42 U.S.C. § 1983.</docketText>"
                "</extension>"
                '<relatedItem type="constituent">'
                '<identifier type="accessId">USCOURTS-ca9-25-12345-0</identifier>'
                "<originInfo><dateIssued>2026-02-20</dateIssued></originInfo>"
                "<extension><docketText>Opinion affirming judgment under 42 U.S.C. § 1983.</docketText></extension>"
                '<location><url displayLabel="PDF">https://www.govinfo.gov/content/pkg/USCOURTS-ca9-25-12345/pdf/USCOURTS-ca9-25-12345-0.pdf</url></location>'
                "</relatedItem>"
                "</mods>"
            ),
            headers={"Content-Type": "application/xml"},
        )
    )
    router.get(
        re.compile(
            r"^https://www\.govinfo\.gov/content/pkg/USCOURTS-ca9-25-12345/pdf/USCOURTS-ca9-25-12345-0\.pdf.*$"
        )
    ).mock(
        return_value=httpx.Response(
            200,
            content=_make_minimal_pdf(
                "Ninth Circuit Opinion in Jane Doe v. Pacific Tech Corp. affirming civil rights relief under 42 U.S.C. 1983."
            ),
            headers={"Content-Type": "application/pdf"},
        )
    )

    scotus_html = (
        "<html><body>"
        '<table class="datatables"><thead><tr>'
        "<th>R-</th><th>Date</th><th>Docket</th><th>Name</th><th>J.</th><th>Citation</th>"
        "</tr></thead><tbody>"
        "<tr><td>1</td><td>2/25/26</td><td>25-100</td>"
        '<td><a href="/opinions/25pdf/25-100_abcd.pdf">Acme Corp. v. United States</a></td>'
        "<td>RO</td><td>609 U.S. 1106</td></tr>"
        "</tbody></table></body></html>"
    )
    router.get(re.compile(r"^https://www\.supremecourt\.gov/opinions/slipopinion/\d+.*$")).mock(
        return_value=httpx.Response(200, text=scotus_html, headers={"Content-Type": "text/html"})
    )
    router.get(re.compile(r"^https://www\.supremecourt\.gov/opinions/\d+pdf/.*\.pdf$")).mock(
        return_value=httpx.Response(
            200,
            content=_make_minimal_pdf(
                "Supreme Court Opinion in Acme Corp. v. United States 609 U.S. 1106 interpreting 42 U.S.C. 1983."
            ),
            headers={"Content-Type": "application/pdf"},
        )
    )


def _instantiate_coordinator(async_pool: AsyncConnectionPool) -> Any:
    """Instantiate CollectionCoordinator cleanly against the SPEC contract."""
    from law_usa.agents.coordinator import CollectionCoordinator

    repo = AsyncLegalDocumentRepository(async_pool)
    sig = inspect.signature(CollectionCoordinator.__init__)
    params = [name for name in sig.parameters if name != "self"]
    kwargs: dict[str, Any] = {}
    for name in params:
        if "repo" in name:
            kwargs[name] = repo
        elif "pool" in name:
            kwargs[name] = async_pool
    if kwargs:
        return CollectionCoordinator(**kwargs)
    return CollectionCoordinator(repo)


async def _run_coordinator(coordinator: Any, *, states: list[str], limit_per_source: int) -> Any:
    """Invoke CollectionCoordinator.run(...) using AgentTask or keyword parameters."""
    from law_usa.agents.base import AgentTask

    sig = inspect.signature(coordinator.run)
    params = list(sig.parameters.keys())
    task_kwargs: dict[str, Any] = {
        "scope": "all",
        "limit_per_source": limit_per_source,
        "since_date": None,
        "resume_from_checkpoint": False,
    }
    task_fields = getattr(AgentTask, "model_fields", {})
    if "states" in task_fields:
        task_kwargs["states"] = states
    task = AgentTask(**task_kwargs)

    if len(params) == 1 and params[0] in {"task", "agent_task"}:
        return await coordinator.run(task)

    call_kwargs: dict[str, Any] = {}
    if "task" in params:
        call_kwargs["task"] = task
    if "scope" in params:
        call_kwargs["scope"] = "all"
    if "states" in params:
        call_kwargs["states"] = states
    if "limit_per_source" in params:
        call_kwargs["limit_per_source"] = limit_per_source
    if "since_date" in params:
        call_kwargs["since_date"] = None
    if "resume_from_checkpoint" in params:
        call_kwargs["resume_from_checkpoint"] = False

    if call_kwargs:
        return await coordinator.run(**call_kwargs)
    return await coordinator.run(task)


def _create_asgi_app(sync_pool: ConnectionPool, async_pool: AsyncConnectionPool) -> Any:
    """Build or obtain the FastAPI app bound to the isolated test DB pool."""
    from law_usa.api.app import create_app

    return create_app(async_pool=async_pool)


def test_state_registry_covers_all_50_us_states_exact_match() -> None:
    from law_usa.agents.state_registry import STATE_REGISTRY

    entries = list(STATE_REGISTRY.values()) if isinstance(STATE_REGISTRY, Mapping) else list(STATE_REGISTRY)
    assert len(entries) == 50

    jurisdictions: set[str] = set()
    state_codes: set[str] = set()

    for key, entry in (
        STATE_REGISTRY.items() if isinstance(STATE_REGISTRY, Mapping) else enumerate(entries)
    ):
        if isinstance(entry, Mapping):
            jurisdiction = entry.get("jurisdiction") or (str(key) if str(key).startswith("US-") else f"US-{key}")
            code = entry.get("state_code") or entry.get("code") or jurisdiction.removeprefix("US-")
            slug = entry.get("cornell_slug") or entry.get("slug") or entry.get("name")
        else:
            jurisdiction = getattr(entry, "jurisdiction", None) or (
                str(key) if str(key).startswith("US-") else f"US-{key}"
            )
            code = getattr(entry, "state_code", None) or getattr(entry, "code", None) or jurisdiction.removeprefix("US-")
            slug = getattr(entry, "cornell_slug", None) or getattr(entry, "slug", None) or getattr(entry, "name", None)

        assert re.fullmatch(r"US-[A-Z]{2}", jurisdiction)
        assert slug and str(slug).strip()
        jurisdictions.add(jurisdiction)
        state_codes.add(code)

    assert state_codes == US_STATE_CODES
    assert jurisdictions == {f"US-{code}" for code in US_STATE_CODES}


async def test_end_to_end_pipeline_idempotency_retrieval_and_api_acceptance(
    sync_pool: ConnectionPool,
    async_pool: AsyncConnectionPool,
    clean_db: None,
) -> None:
    target_states = ["CA", "NY", "TX"]
    coordinator = _instantiate_coordinator(async_pool)

    # 1. Run CollectionCoordinator end-to-end with mocked HTTP into law_in_usa_test
    with respx.mock(assert_all_mocked=True, assert_all_called=False) as router:
        _install_mock_legal_sources(router)
        await _run_coordinator(coordinator, states=target_states, limit_per_source=2)

    with sync_pool.connection() as conn:
        rows = conn.execute(
            """
            SELECT jurisdiction, doc_type, doc_subtype, canonical_id, citation,
                   effective_or_decision_date, source_name, source_url, content_text, content_hash
            FROM legal_documents
            ORDER BY id
            """
        ).fetchall()

    assert len(rows) >= 7  # ecfr + federal_register + govinfo + 3 states + uscourts/scotus

    for (
        jurisdiction,
        doc_type,
        doc_subtype,
        canonical_id,
        citation,
        eff_date,
        source_name,
        source_url,
        content_text,
        content_hash,
    ) in rows:
        assert jurisdiction is not None and re.fullmatch(r"US-(FED|[A-Z]{2})", jurisdiction)
        assert doc_type in {DocType.FEDERAL_LAW.value, DocType.STATE_LAW.value, DocType.CASE.value}
        assert doc_subtype and doc_subtype.strip()
        assert canonical_id and canonical_id.strip()
        assert citation is not None and citation.strip()
        assert isinstance(eff_date, date)
        assert source_name and source_name.strip()
        assert source_url is not None and re.match(r"^https?://", source_url)
        assert content_text is not None and content_text.strip()
        assert content_hash is not None and _SHA256_RE.fullmatch(content_hash)

    jurisdictions_present = {r[0] for r in rows}
    doc_types_present = {r[1] for r in rows}
    sources_present = {r[6] for r in rows}

    assert "US-FED" in jurisdictions_present
    for state_code in target_states:
        assert f"US-{state_code}" in jurisdictions_present
    assert {DocType.FEDERAL_LAW.value, DocType.STATE_LAW.value, DocType.CASE.value}.issubset(
        doc_types_present
    )
    assert any("ecfr" in s for s in sources_present)
    assert any("federal_register" in s for s in sources_present)
    assert any("govinfo" in s for s in sources_present)
    assert any("scotus" in s for s in sources_present)

    initial_count = len(rows)

    # 2. Re-run CollectionCoordinator over identical overlapping responses -> 100% idempotent
    with respx.mock(assert_all_mocked=True, assert_all_called=False) as router:
        _install_mock_legal_sources(router)
        second_result = await _run_coordinator(coordinator, states=target_states, limit_per_source=2)

    if isinstance(second_result, Mapping):
        for report in second_result.values():
            if hasattr(report, "inserted"):
                assert report.inserted == 0
    elif isinstance(second_result, list):
        for report in second_result:
            if hasattr(report, "inserted"):
                assert report.inserted == 0
    elif hasattr(second_result, "inserted"):
        assert second_result.inserted == 0

    with sync_pool.connection() as conn:
        post_rerun_count = conn.execute("SELECT count(*) FROM legal_documents").fetchone()[0]
        dup_count = conn.execute(
            """
            SELECT count(*) FROM (
                SELECT jurisdiction, doc_type, canonical_id
                FROM legal_documents
                GROUP BY jurisdiction, doc_type, canonical_id
                HAVING count(*) > 1
            ) d
            """
        ).fetchone()[0]
        runs_count = conn.execute("SELECT count(*) FROM collection_runs").fetchone()[0]

    assert post_rerun_count == initial_count
    assert dup_count == 0
    assert runs_count >= 2

    # 3. Black-box LegalEvidenceRetriever verification
    from law_usa.retrieval.retriever import EvidenceQuery, LegalEvidenceRetriever

    retriever = LegalEvidenceRetriever(sync_pool)

    # 3a. Keyword / legal concept query
    kw_res = retriever.search(EvidenceQuery(q="civil rights deprivation", limit=10))
    assert kw_res.items
    for item in kw_res.items:
        assert item.citation.strip()
        assert item.snippet.strip()
        assert item.provenance.get("source_url")
        assert isinstance(item.relevance_score, float)
    assert any("1983" in item.citation or "1983" in item.snippet for item in kw_res.items)

    # 3b. State-specific law lookup (US-CA + state_law only)
    ca_res = retriever.search(
        EvidenceQuery(
            q="consumer privacy",
            jurisdictions=["US-CA"],
            doc_types=[DocType.STATE_LAW],
            limit=10,
        )
    )
    assert ca_res.items
    assert all(item.jurisdiction == "US-CA" for item in ca_res.items)
    assert all(item.doc_type == DocType.STATE_LAW for item in ca_res.items)

    # 3c. Recent case lookup with q=None -> non-null relevance_score and sorted by recency
    case_res = retriever.search(
        EvidenceQuery(q=None, doc_types=[DocType.CASE], limit=10)
    )
    assert len(case_res.items) >= 2
    assert all(item.doc_type == DocType.CASE for item in case_res.items)
    assert all(item.relevance_score is not None for item in case_res.items)
    case_dates = [item.effective_or_decision_date for item in case_res.items]
    assert case_dates == sorted(case_dates, reverse=True)

    # 3d. Exact and fuzzy citation lookup via retriever
    exact_cite_items = retriever.lookup_by_citation("42 U.S.C. § 1983")
    assert exact_cite_items
    assert any("1983" in item.citation for item in exact_cite_items)

    fuzzy_cite_items = retriever.lookup_by_citation("42 USC 1983")
    assert fuzzy_cite_items
    assert any("1983" in item.citation for item in fuzzy_cite_items)

    # 4. Black-box FastAPI ASGI acceptance checks
    app = _create_asgi_app(sync_pool, async_pool)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        health_resp = await client.get("/health")
        assert health_resp.status_code == 200

        # POST /v1/evidence/search - keyword search
        search_resp = await client.post(
            "/v1/evidence/search",
            json={"q": "consumer privacy", "limit": 10},
        )
        assert search_resp.status_code == 200
        search_payload = search_resp.json()
        assert search_payload["items"]
        first_item = search_payload["items"][0]
        assert first_item["citation"]
        assert first_item["snippet"]
        assert first_item["provenance"]["source_url"]

        # POST /v1/evidence/search - state-specific law lookup
        state_resp = await client.post(
            "/v1/evidence/search",
            json={
                "jurisdictions": ["US-CA"],
                "doc_types": ["state_law"],
                "limit": 10,
            },
        )
        assert state_resp.status_code == 200
        state_items = state_resp.json()["items"]
        assert state_items
        assert all(it["jurisdiction"] == "US-CA" and it["doc_type"] == "state_law" for it in state_items)

        # POST /v1/evidence/search - recent case lookup (q=None)
        cases_resp = await client.post(
            "/v1/evidence/search",
            json={"q": None, "doc_types": ["case"], "limit": 10},
        )
        assert cases_resp.status_code == 200
        case_items = cases_resp.json()["items"]
        assert len(case_items) >= 2
        assert all(it["relevance_score"] is not None for it in case_items)
        api_case_dates = [it["effective_or_decision_date"] for it in case_items]
        assert api_case_dates == sorted(api_case_dates, reverse=True)

        # POST /v1/evidence/search - citation lookup
        cite_search_resp = await client.post(
            "/v1/evidence/search",
            json={"citation": "609 U.S. 1106", "limit": 5},
        )
        assert cite_search_resp.status_code == 200
        assert any("609 U.S. 1106" in it["citation"] for it in cite_search_resp.json()["items"])

        # GET /v1/evidence/citation/{citation} - exact and fuzzy
        exact_cite_resp = await client.get(f"/v1/evidence/citation/{quote('42 U.S.C. § 1983', safe='')}")
        assert exact_cite_resp.status_code == 200
        exact_cite_data = exact_cite_resp.json()
        exact_items = exact_cite_data if isinstance(exact_cite_data, list) else exact_cite_data["items"]
        assert any("1983" in it["citation"] for it in exact_items)

        fuzzy_cite_resp = await client.get(f"/v1/evidence/citation/{quote('609 US 1106', safe='')}")
        assert fuzzy_cite_resp.status_code == 200
        fuzzy_cite_data = fuzzy_cite_resp.json()
        fuzzy_items = fuzzy_cite_data if isinstance(fuzzy_cite_data, list) else fuzzy_cite_data["items"]
        assert any("609 U.S. 1106" in it["citation"] for it in fuzzy_items)

        # GET /v1/evidence/documents/{document_id}
        doc_id = search_payload["items"][0]["evidence_id"]
        doc_resp = await client.get(f"/v1/evidence/documents/{doc_id}")
        assert doc_resp.status_code == 200
        assert doc_resp.json()["evidence_id"] == doc_id

        # GET /v1/evidence/stats
        stats_resp = await client.get("/v1/evidence/stats")
        assert stats_resp.status_code == 200
        stats_data = stats_resp.json()
        stats_text = str(stats_data)
        assert str(initial_count) in stats_text or stats_data.get("total_documents") == initial_count
        if "by_jurisdiction" in stats_data:
            assert stats_data["by_jurisdiction"]["US-FED"] >= 3
            for sc in target_states:
                assert stats_data["by_jurisdiction"][f"US-{sc}"] >= 1
        if "by_doc_type" in stats_data:
            assert stats_data["by_doc_type"]["federal_law"] >= 3
            assert stats_data["by_doc_type"]["state_law"] >= 3
            assert stats_data["by_doc_type"]["case"] >= 2
