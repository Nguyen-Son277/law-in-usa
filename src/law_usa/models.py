from __future__ import annotations

import hashlib
import re
from datetime import date, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, HttpUrl, field_validator, model_validator

US_STATE_CODES: frozenset[str] = frozenset(
    {
        "AL",
        "AK",
        "AZ",
        "AR",
        "CA",
        "CO",
        "CT",
        "DE",
        "FL",
        "GA",
        "HI",
        "ID",
        "IL",
        "IN",
        "IA",
        "KS",
        "KY",
        "LA",
        "ME",
        "MD",
        "MA",
        "MI",
        "MN",
        "MS",
        "MO",
        "MT",
        "NE",
        "NV",
        "NH",
        "NJ",
        "NM",
        "NY",
        "NC",
        "ND",
        "OH",
        "OK",
        "OR",
        "PA",
        "RI",
        "SC",
        "SD",
        "TN",
        "TX",
        "UT",
        "VT",
        "VA",
        "WA",
        "WV",
        "WI",
        "WY",
    }
)

ESTIMATED_FALLBACK_DATE = date(2025, 1, 1)

_JURISDICTION_RE = re.compile(r"^US-(FED|[A-Z]{2})$")
_HORIZONTAL_WS_RE = re.compile(r"[ \t\f\v]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")

_CITATION_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Federal Statutes: e.g. 42 U.S.C. § 1983, 18 U.S.C. § 1030(a)(1)
    re.compile(r"\b\d+\s+U\.?S\.?C\.?\s*§+\s*[0-9A-Za-z]+(?:[.-][0-9A-Za-z]+)*(?:\([0-9A-Za-z]+\))*"),
    # Federal Regulations: e.g. 17 C.F.R. § 240.10b-5, 29 C.F.R. Part 1910
    re.compile(r"\b\d+\s+C\.?F\.?R\.?\s*(?:§+\s*|Part\s+)[0-9A-Za-z]+(?:[.-][0-9A-Za-z]+)*(?:\([0-9A-Za-z]+\))*"),
    # US Supreme Court Reports: e.g. 609 U.S. 1106
    re.compile(r"\b\d+\s+U\.S\.\s+\d+\b"),
    # Federal Reporters: e.g. 123 F.3d 456, 500 F. Supp. 2d 100
    re.compile(r"\b\d+\s+F\.\s*(?:2d|3d|4th|Supp\.?(?:\s*(?:2d|3d))?|App'x)\s+\d+\b"),
    # Public Law: e.g. Pub. L. 117-58, Pub. L. No. 118-42
    re.compile(r"\bPub\.?\s*L\.?\s*(?:No\.?\s*)?\d+-\d+\b"),
    # Federal Register: e.g. 89 Fed. Reg. 12345
    re.compile(r"\b\d+\s+Fed\.?\s*Reg\.?\s+\d+\b"),
    # State Codes & Regulations (Bluebook state abbreviations + common code names)
    re.compile(
        r"\b(?:Ala|Alaska|Ariz|Ark|Cal|Colo|Conn|Del|Fla|Ga|Haw|Idaho|Ill|Ind|Iowa|Kan|Ky|La|Me|Md|Mass|Mich|Minn|Miss|Mo|Mont|Neb|Nev|N\.H|N\.J|N\.M|N\.Y|N\.C|N\.D|Ohio|Okla|Or|Pa|R\.I|S\.C|S\.D|Tenn|Tex|Utah|Vt|Va|Wash|W\.Va|Wis|Wyo)\.?"
        r"(?:\s+(?:Code\s+Regs|Rev\.?\s+Stat|Gen\.?\s+Laws|Comp\.?\s+Stat|Ann\.?\s+Stat|Civ\.?\s+Code|Penal\s+Code|Bus\.?\s*&\s*(?:Prof|Com)\.?\s*Code|Stat|Code|Law))+"
        r"(?:\s+(?:Ann|Tit)\.?\s*\d+[:,]?)?\s*§+\s*[0-9A-Za-z]+(?:[.-][0-9A-Za-z]+)*(?:\([0-9A-Za-z]+\))*"
    ),
)


class DocType(StrEnum):
    FEDERAL_LAW = "federal_law"
    STATE_LAW = "state_law"
    CASE = "case"


class DatePrecision(StrEnum):
    DAY = "day"
    MONTH = "month"
    YEAR = "year"
    ESTIMATED = "estimated"


def strip_nul(value: str) -> str:
    """Remove NUL bytes incompatible with PostgreSQL text/jsonb."""
    return value.replace("\x00", "")


def normalize_inline_text(value: str) -> str:
    """Strip NUL bytes and collapse all whitespace runs to single spaces."""
    return " ".join(strip_nul(value).split())


def normalize_body_text(value: str) -> str:
    """Strip NUL bytes and normalize line/horizontal whitespace while preserving paragraphs."""
    cleaned = strip_nul(value).replace("\r\n", "\n").replace("\r", "\n")
    lines = [_HORIZONTAL_WS_RE.sub(" ", line).strip() for line in cleaned.split("\n")]
    joined = "\n".join(lines)
    return _MULTI_NEWLINE_RE.sub("\n\n", joined).strip()


def sanitize_metadata(value: Any) -> Any:
    """Recursively strip NUL bytes from strings inside metadata containers."""
    if isinstance(value, str):
        return strip_nul(value)
    if isinstance(value, dict):
        return {sanitize_metadata(k): sanitize_metadata(v) for k, v in value.items()}
    if isinstance(value, list):
        return [sanitize_metadata(item) for item in value]
    if isinstance(value, tuple):
        return [sanitize_metadata(item) for item in value]
    return value


def validate_jurisdiction(jurisdiction: str) -> str:
    """Validate US-FED or US-<50 state code> jurisdiction format."""
    cleaned = normalize_inline_text(jurisdiction).upper()
    match = _JURISDICTION_RE.match(cleaned)
    if not match:
        raise ValueError(
            f"Invalid jurisdiction '{jurisdiction}': must match ^US-(FED|[A-Z]{{2}})$"
        )
    code = match.group(1)
    if code != "FED" and code not in US_STATE_CODES:
        raise ValueError(f"Unsupported US state code in jurisdiction: '{cleaned}'")
    return cleaned


def bound_canonical_id(raw_id: str) -> str:
    """Normalize and bound canonical_id to <= 256 chars using deterministic hash suffix if > 200."""
    cleaned = normalize_inline_text(raw_id)
    if not cleaned:
        raise ValueError("canonical_id must not be empty")
    if len(cleaned) <= 200:
        return cleaned
    digest = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()[:16]
    return f"{cleaned[:200]}-{digest}"


def derive_summary(content_text: str, max_length: int = 600) -> str:
    """Derive a concise <= 600-char summary from content_text."""
    collapsed = normalize_inline_text(content_text)
    if len(collapsed) <= max_length:
        return collapsed
    cutoff = max_length - 3
    sliced = collapsed[:cutoff]
    last_space = sliced.rfind(" ")
    if last_space > cutoff // 2:
        sliced = sliced[:last_space]
    return f"{sliced.rstrip()}..."


def extract_citations(text: str) -> list[str]:
    """Extract deduplicated legal citations from text in order of appearance."""
    if not text:
        return []
    found: list[str] = []
    seen: set[str] = set()
    matches: list[tuple[int, str]] = []
    for pattern in _CITATION_PATTERNS:
        for m in pattern.finditer(text):
            cleaned = normalize_inline_text(m.group(0))
            if cleaned:
                matches.append((m.start(), cleaned))
    matches.sort(key=lambda item: item[0])
    for _, cite in matches:
        if cite not in seen:
            seen.add(cite)
            found.append(cite)
    return found


def compute_content_hash(
    *,
    jurisdiction: str,
    doc_type: DocType | str,
    canonical_id: str,
    citation: str,
    title: str,
    effective_or_decision_date: date,
    content_text: str,
) -> str:
    """Compute deterministic 64-char lowercase SHA-256 hex digest for change detection."""
    payload = "\x1f".join(
        [
            jurisdiction,
            str(doc_type),
            canonical_id,
            citation,
            title,
            effective_or_decision_date.isoformat(),
            content_text,
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class RawLegalRecord(BaseModel):
    """Raw record emitted by source adapters prior to normalization."""

    jurisdiction: str
    doc_type: DocType
    doc_subtype: str
    raw_identifier: str
    citation: str
    docket_number: str | None = None
    title: str
    effective_or_decision_date: date | None = None
    date_precision: DatePrecision = DatePrecision.DAY
    source_name: str
    source_url: HttpUrl
    court_or_agency: str | None = None
    parties: list[str] = Field(default_factory=list)
    summary: str = ""
    content_text: str
    raw_metadata: dict[str, Any] = Field(default_factory=dict)


class NormalizedLegalDocument(BaseModel):
    """Validated, bounded, deduplication-ready legal document."""

    jurisdiction: str
    doc_type: DocType
    doc_subtype: str
    canonical_id: str
    citation: str
    docket_number: str | None = None
    title: str
    effective_or_decision_date: date
    date_precision: DatePrecision = DatePrecision.DAY
    source_name: str
    source_url: HttpUrl
    court_or_agency: str | None = None
    parties: list[str] = Field(default_factory=list)
    summary: str = ""
    content_text: str
    citations_referenced: list[str] = Field(default_factory=list)
    raw_metadata: dict[str, Any] = Field(default_factory=dict)
    content_hash: str = ""

    @field_validator("jurisdiction")
    @classmethod
    def _validate_jurisdiction(cls, value: str) -> str:
        return validate_jurisdiction(value)

    @model_validator(mode="after")
    def _normalize_and_validate(self) -> NormalizedLegalDocument:
        metadata = sanitize_metadata(dict(self.raw_metadata))

        self.doc_subtype = normalize_inline_text(self.doc_subtype)
        if not self.doc_subtype:
            raise ValueError("doc_subtype must not be empty")

        self.source_name = normalize_inline_text(self.source_name)
        if not self.source_name:
            raise ValueError("source_name must not be empty")

        self.canonical_id = bound_canonical_id(self.canonical_id)

        cleaned_citation = normalize_inline_text(self.citation)
        if not cleaned_citation:
            raise ValueError("citation must not be empty")
        if len(cleaned_citation) > 256:
            metadata.setdefault("full_citation", cleaned_citation)
            cleaned_citation = f"{cleaned_citation[:253].rstrip()}..."
        self.citation = cleaned_citation

        if self.docket_number is not None:
            cleaned_docket = normalize_inline_text(self.docket_number)
            if not cleaned_docket:
                self.docket_number = None
            elif len(cleaned_docket) > 128:
                metadata.setdefault("full_docket_number", cleaned_docket)
                self.docket_number = f"{cleaned_docket[:125].rstrip()}..."
            else:
                self.docket_number = cleaned_docket

        cleaned_title = normalize_inline_text(self.title)
        if not cleaned_title:
            raise ValueError("title must not be empty")
        self.title = cleaned_title

        if self.court_or_agency is not None:
            cleaned_court = normalize_inline_text(self.court_or_agency)
            self.court_or_agency = cleaned_court or None

        self.parties = [
            p for p in (normalize_inline_text(item) for item in self.parties) if p
        ]

        cleaned_content = normalize_body_text(self.content_text)
        if not cleaned_content:
            raise ValueError("content_text must not be empty")
        self.content_text = cleaned_content

        cleaned_summary = normalize_inline_text(self.summary)
        if not cleaned_summary:
            cleaned_summary = derive_summary(self.content_text, max_length=600)
        elif len(cleaned_summary) > 600:
            cleaned_summary = derive_summary(cleaned_summary, max_length=600)
        self.summary = cleaned_summary

        if not self.citations_referenced:
            self.citations_referenced = extract_citations(
                f"{self.title}\n{self.summary}\n{self.content_text}"
            )
        else:
            deduped_refs: list[str] = []
            seen_refs: set[str] = set()
            for ref in self.citations_referenced:
                cleaned_ref = normalize_inline_text(ref)
                if cleaned_ref and cleaned_ref not in seen_refs:
                    seen_refs.add(cleaned_ref)
                    deduped_refs.append(cleaned_ref)
            self.citations_referenced = deduped_refs

        self.raw_metadata = metadata

        cleaned_hash = normalize_inline_text(self.content_hash).lower()
        if not cleaned_hash:
            self.content_hash = compute_content_hash(
                jurisdiction=self.jurisdiction,
                doc_type=self.doc_type,
                canonical_id=self.canonical_id,
                citation=self.citation,
                title=self.title,
                effective_or_decision_date=self.effective_or_decision_date,
                content_text=self.content_text,
            )
        else:
            if len(cleaned_hash) != 64 or not all(
                c in "0123456789abcdef" for c in cleaned_hash
            ):
                raise ValueError("content_hash must be a 64-char lowercase SHA-256 hex digest")
            self.content_hash = cleaned_hash

        return self

    @classmethod
    def from_raw(cls, raw: RawLegalRecord) -> NormalizedLegalDocument:
        """Convert a RawLegalRecord into a validated NormalizedLegalDocument."""
        resolved_date = raw.effective_or_decision_date
        resolved_precision = raw.date_precision
        if resolved_date is None:
            last_mod = raw.raw_metadata.get("last_modified")
            if isinstance(last_mod, datetime):
                resolved_date = last_mod.date()
            elif isinstance(last_mod, date):
                resolved_date = last_mod
            elif isinstance(last_mod, str) and last_mod.strip():
                try:
                    resolved_date = date.fromisoformat(last_mod.strip()[:10])
                except ValueError:
                    resolved_date = ESTIMATED_FALLBACK_DATE
            else:
                resolved_date = ESTIMATED_FALLBACK_DATE
            resolved_precision = DatePrecision.ESTIMATED

        return cls(
            jurisdiction=raw.jurisdiction,
            doc_type=raw.doc_type,
            doc_subtype=raw.doc_subtype,
            canonical_id=raw.raw_identifier,
            citation=raw.citation,
            docket_number=raw.docket_number,
            title=raw.title,
            effective_or_decision_date=resolved_date,
            date_precision=resolved_precision,
            source_name=raw.source_name,
            source_url=raw.source_url,
            court_or_agency=raw.court_or_agency,
            parties=raw.parties,
            summary=raw.summary,
            content_text=raw.content_text,
            raw_metadata=raw.raw_metadata,
        )
