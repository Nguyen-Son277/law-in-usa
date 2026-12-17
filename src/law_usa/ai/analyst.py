from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections.abc import Callable
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field

from law_usa.agents.on_demand_fetcher import OnDemandFetchResult, OnDemandLegalFetcher
from law_usa.agents.state_registry import STATE_REGISTRY
from law_usa.ai.packer import EvidencePack, EvidencePacker
from law_usa.config import Settings, get_settings
from law_usa.models import (
    DocType,
    StructuredFederalCitation,
    extract_citations,
    parse_structured_federal_citation,
    validate_jurisdiction,
)
from law_usa.retrieval.retriever import (
    AsyncLegalEvidenceRetriever,
    EvidenceItem,
    EvidenceQuery,
    SearchMode,
)
from law_usa.sources.firecrawl import (
    FIRECRAWL_RETRIEVAL_MODE,
    FirecrawlConfigStore,
    FirecrawlLegalSearchService,
    FirecrawlPersistOutcome,
    best_matching_passage,
)

logger = logging.getLogger(__name__)

EmbedScheduler = Callable[[list[int]], None]

# Sufficiency gate thresholds (per jurisdiction). A jurisdiction counts as covered when it has an
# exact citation/Firecrawl hit, a law document whose title/citation covers >= half of the topic
# terms, or a strong lexical/semantic match.
GAP_MIN_TOPIC_COVERAGE = 0.5
GAP_MIN_SEMANTIC_SCORE = 0.55
GAP_MIN_LEXICAL_SCORE = 0.3
MAX_FIRECRAWL_QUERIES_PER_ANALYSIS = 3
# Up to this many target states get their own retrieval branch (beyond it: one combined branch).
MAX_PER_STATE_BRANCHES = 6
MAX_SUGGESTED_CITATIONS = 2

_TOPIC_STOPWORDS: frozenset[str] = frozenset(
    {
        "what", "which", "when", "where", "does", "that", "this", "with", "from", "under",
        "about", "laws", "state", "states", "federal", "statute", "statutes", "statutory",
        "govern", "governs", "governing", "apply", "applies", "there", "their", "they",
        "have", "into", "than", "then", "each", "also", "other", "united",
        "code", "section", "sections", "provision", "provisions",
    }
)
# Tokens of all 50 state names ("new", "york", "north", "carolina", ...) are not topic terms.
_STATE_NAME_TOKENS: frozenset[str] = frozenset(
    tok for entry in STATE_REGISTRY.values() for tok in entry.name.lower().split()
)


def _topic_terms(text: str) -> list[str]:
    """Extract up to 8 distinctive lowercase topic terms (>= 4 chars) from an English query."""
    terms: list[str] = []
    for tok in re.findall(r"[a-z][a-z'\-]{3,}", (text or "").lower()):
        tok = tok.strip("'-")
        if (
            len(tok) < 4
            or tok in _TOPIC_STOPWORDS
            or tok in _STATE_NAME_TOKENS
            or tok in terms
        ):
            continue
        terms.append(tok)
    return terms[:8]


def _term_stem(term: str) -> str:
    return term[: min(len(term), 6)]


def _topic_coverage(item: EvidenceItem, terms: list[str]) -> float:
    if not terms:
        return 0.0
    haystack = f"{item.title} {item.citation}".lower()
    hits = sum(1 for t in terms if _term_stem(t) in haystack)
    return hits / len(terms)


def assess_jurisdiction_gaps(
    items: list[EvidenceItem],
    target_jurisdictions: list[str],
    topic_query: str,
    *,
    anchor_ids: set[int] | None = None,
) -> list[str]:
    """Return the target jurisdictions whose retrieved evidence is missing or off-topic.

    ``anchor_ids`` are the evidence ids of citations the user (or planner) explicitly asked for.
    When given, only those citation-mode hits prove coverage: incidental cross-reference lookups
    (``retrieval_mode="citation"`` with a citation-similarity ``lexical_score``) say nothing about
    whether the jurisdiction's evidence is on topic. ``None`` keeps the legacy behaviour where any
    citation-mode hit counts.
    """
    terms = _topic_terms(topic_query)
    gaps: list[str] = []
    for jur in target_jurisdictions:
        jur_items = [it for it in items if it.jurisdiction == jur]
        if not jur_items:
            gaps.append(jur)
            continue

        def _is_anchor(it: EvidenceItem) -> bool:
            if it.retrieval_mode == FIRECRAWL_RETRIEVAL_MODE:
                return True
            if it.retrieval_mode != "citation":
                return False
            return anchor_ids is None or it.evidence_id in anchor_ids

        if any(_is_anchor(it) for it in jur_items):
            continue
        if not terms:
            continue
        law_items = [it for it in jur_items if it.doc_type != DocType.CASE] or jur_items
        best_cov = max(_topic_coverage(it, terms) for it in law_items)
        max_sem = max((it.semantic_score or 0.0) for it in law_items)
        # Citation-lookup lexical scores measure citation similarity, not topical relevance.
        max_lex = max(
            (
                (it.lexical_score or 0.0)
                for it in law_items
                if it.retrieval_mode != "citation"
            ),
            default=0.0,
        )
        if (
            best_cov >= GAP_MIN_TOPIC_COVERAGE
            or max_sem >= GAP_MIN_SEMANTIC_SCORE
            or max_lex >= GAP_MIN_LEXICAL_SCORE
        ):
            continue
        gaps.append(jur)
    return gaps


# Full state names, longest first so "West Virginia" is removed before "Virginia".
_STATE_NAME_RE = re.compile(
    r"\b(?:"
    + "|".join(
        re.escape(name)
        for name in sorted(
            (entry.name for entry in STATE_REGISTRY.values()), key=len, reverse=True
        )
    )
    + r")\b",
    re.IGNORECASE,
)
_FIRECRAWL_GENERIC_RE = re.compile(
    r"\b(?:OR|federal|state|states|statutes?|laws?|U\.?S\.?\s+Code|United)\b",
    re.IGNORECASE,
)


def _firecrawl_topic(topic_query: str) -> str:
    """Strip other jurisdictions' names and generic words so each gap query stays on one state."""
    topic = re.sub(r"[\"()]", " ", topic_query or "")
    topic = _STATE_NAME_RE.sub(" ", topic)
    topic = _FIRECRAWL_GENERIC_RE.sub(" ", topic)
    topic = re.sub(r"\s+([,;:])", r"\1", topic)
    topic = " ".join(topic.split()).strip(" ,;:-")
    return topic[:220]


def build_firecrawl_query(jurisdiction: str, topic_query: str) -> str:
    """Build a focused Firecrawl web query for one jurisdiction's evidence gap."""
    topic = _firecrawl_topic(topic_query)
    if not topic:
        topic = " ".join(re.sub(r"[\"()]|\bOR\b", " ", topic_query or "").split())[:220]
    if jurisdiction == "US-FED":
        return f"federal statute U.S. Code {topic}".strip()
    code = jurisdiction.split("-", 1)[-1]
    entry = STATE_REGISTRY.get(code)
    state_name = entry.name if entry else code
    return f"{state_name} state statute {topic}".strip()

_HANDLE_RE = re.compile(r"\[E(\d+)\]")
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
_VIETNAMESE_DIACRITIC_RE = re.compile(
    r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]",
    re.IGNORECASE,
)

# Map full state names (lowercase) to canonical US-XX jurisdiction codes for deterministic fallback
_STATE_NAME_TO_JUR: dict[str, str] = {
    entry.name.lower(): entry.jurisdiction for entry in STATE_REGISTRY.values()
}


class ChatMessage(BaseModel):
    """Single message in a multi-turn legal Q&A conversation."""

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=12000)


class ResearchQueryPlan(BaseModel):
    """Transparent plan showing how the user's question was translated and dispatched to PostgreSQL."""

    original_question: str
    english_search_query: str
    secondary_queries: list[str] = Field(default_factory=list)
    extracted_citations: list[str] = Field(default_factory=list)
    suggested_citations: list[str] = Field(default_factory=list)
    inferred_jurisdictions: list[str] = Field(default_factory=list)
    response_language: str = "en"
    planner_used_llm: bool = False


class CitationAudit(BaseModel):
    """Automated anti-hallucination audit of [E#] handles cited in the AI conclusion."""

    cited_handles: list[str] = Field(default_factory=list)
    verified_handles: list[str] = Field(default_factory=list)
    unverified_handles: list[str] = Field(default_factory=list)
    total_available: int = 0
    all_verified: bool = True


class AnalysisTiming(BaseModel):
    """Breakdown of latency across query planning, PostgreSQL retrieval, and LLM synthesis."""

    planning_ms: float = 0.0
    retrieval_ms: float = 0.0
    synthesis_ms: float = 0.0
    total_ms: float = 0.0


class LegalAnalysisBrief(BaseModel):
    """Structured legal analysis grounded in retrieved U.S. statutes and case law."""

    question: str
    jurisdictions_analyzed: list[str] = Field(default_factory=list)
    search_mode_used: str = "lexical"
    synthesis_mode: str = "deterministic_evidence_brief"
    conclusion: str
    evidence_pack: EvidencePack
    cross_referenced_authorities: list[str] = Field(default_factory=list)
    research_plan: ResearchQueryPlan | None = None
    citation_audit: CitationAudit = Field(default_factory=CitationAudit)
    timing: AnalysisTiming = Field(default_factory=AnalysisTiming)
    llm_model_used: str | None = None
    llm_error: str | None = None
    evidence_gaps: list[str] = Field(default_factory=list)
    firecrawl_used: bool = False
    firecrawl_added_count: int = 0
    firecrawl_new_documents: int = 0
    firecrawl_queries: list[str] = Field(default_factory=list)
    firecrawl_errors: list[str] = Field(default_factory=list)
    suggested_citations_fetched: list[str] = Field(default_factory=list)


_DIRECT_CITATION_STOPWORDS: frozenset[str] = frozenset(
    {
        # English conversational / statutory stopwords
        "what",
        "is",
        "are",
        "was",
        "were",
        "does",
        "do",
        "did",
        "say",
        "says",
        "mean",
        "means",
        "about",
        "explain",
        "describe",
        "summarize",
        "summary",
        "tell",
        "me",
        "the",
        "a",
        "an",
        "under",
        "of",
        "in",
        "on",
        "to",
        "for",
        "cover",
        "covers",
        "governing",
        "law",
        "statute",
        "regulation",
        "rule",
        "section",
        "code",
        "federal",
        "please",
        # Vietnamese conversational / statutory stopwords
        "luật",
        "điều",
        "khoản",
        "quy",
        "định",
        "gì",
        "là",
        "về",
        "của",
        "ở",
        "trong",
        "theo",
        "những",
        "nào",
        "thế",
        "giải",
        "thích",
        "cho",
        "tôi",
        "biết",
        "xin",
        "hỏi",
    }
)


def _is_exact_primary_item(
    item: EvidenceItem, parsed: StructuredFederalCitation
) -> bool:
    if item.doc_type != DocType.FEDERAL_LAW:
        return False
    lower_cits = {c.lower() for c in parsed.candidate_citations}
    upper_ids = {cid.upper() for cid in parsed.candidate_canonical_ids}
    return (
        item.citation.lower() in lower_cits
        or item.canonical_id.upper() in upper_ids
    )


def _is_direct_citation_text(
    question: str,
    extracted_citations: list[str],
) -> bool:
    """Return True if stripping extracted citations + punctuation + bilingual stopwords leaves <= 1 token."""
    if not extracted_citations:
        return False
    stripped = question or ""
    candidates = sorted(
        {c for c in [*extracted_citations, *extract_citations(stripped)] if c},
        key=len,
        reverse=True,
    )
    for cite in candidates:
        stripped = re.sub(re.escape(cite), " ", stripped, flags=re.IGNORECASE)
    stripped = re.sub(r"[^\w\s]|_", " ", stripped.lower(), flags=re.UNICODE)
    remaining = [
        tok
        for tok in stripped.split()
        if tok and tok not in _DIRECT_CITATION_STOPWORDS
    ]
    return len(remaining) <= 1


def detect_response_language(text: str) -> str:
    """Detect whether the question is Vietnamese or English."""
    if _VIETNAMESE_DIACRITIC_RE.search(text or ""):
        return "vi"
    return "en"


def infer_jurisdictions_from_text(text: str) -> list[str]:
    """Deterministically detect explicitly mentioned US states in free text."""
    lower = (text or "").lower()
    found: list[str] = []
    for state_name, jur in _STATE_NAME_TO_JUR.items():
        if re.search(rf"\b{re.escape(state_name)}\b", lower):
            if jur not in found:
                found.append(jur)
    return found


def audit_citations(conclusion: str, evidence_pack: EvidencePack) -> CitationAudit:
    """Verify every [E#] bracketed handle cited in conclusion against evidence_pack entries."""
    available = {entry.handle for entry in evidence_pack.entries}
    cited: list[str] = []
    seen: set[str] = set()
    for match in _HANDLE_RE.finditer(conclusion or ""):
        handle = f"[E{match.group(1)}]"
        if handle not in seen:
            seen.add(handle)
            cited.append(handle)

    verified = [h for h in cited if h in available]
    unverified = [h for h in cited if h not in available]
    return CitationAudit(
        cited_handles=cited,
        verified_handles=verified,
        unverified_handles=unverified,
        total_available=len(evidence_pack.entries),
        all_verified=(len(unverified) == 0),
    )


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    if not raw_text or not raw_text.strip():
        return None
    fenced = _JSON_FENCE_RE.search(raw_text)
    candidate = fenced.group(1) if fenced else raw_text.strip()
    try:
        parsed = json.loads(candidate)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    start = candidate.find("{")
    end = candidate.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(candidate[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    return None


def _normalize_jurisdiction_list(values: Any) -> list[str]:
    if not isinstance(values, list):
        return []
    out: list[str] = []
    for raw in values:
        token = str(raw or "").strip().upper()
        if not token:
            continue
        if len(token) == 2 and token in STATE_REGISTRY:
            token = f"US-{token}"
        elif token.lower() in _STATE_NAME_TO_JUR:
            token = _STATE_NAME_TO_JUR[token.lower()]
        try:
            valid = validate_jurisdiction(token)
            if valid not in out:
                out.append(valid)
        except ValueError:
            continue
    return out


class LegalAnalystAgent:
    """Multi-step bilingual legal research & citation-verified analysis agent.

    1. Translates/rewrites the user's question (+ optional chat history) into English U.S. legal
       search queries, extracted citations, and inferred jurisdictions.
    2. Runs parallel retrieval across federal statutes, court cases, and state laws + citation lookup.
    3. Packs deduplicated, authority-ordered evidence within a token budget.
    4. Synthesizes an IRAC-style legal answer via the .env OpenAI-compatible Chat LLM (or falls
       back cleanly to a deterministic evidence brief) and audits every cited [E#] handle.
    """

    def __init__(
        self,
        retriever: AsyncLegalEvidenceRetriever,
        *,
        settings: Settings | None = None,
        http_client: httpx.AsyncClient | None = None,
        on_demand_fetcher: OnDemandLegalFetcher | None = None,
        firecrawl_service: FirecrawlLegalSearchService | None = None,
        firecrawl_config_store: FirecrawlConfigStore | None = None,
        embed_scheduler: EmbedScheduler | None = None,
    ) -> None:
        self._retriever = retriever
        self._settings = settings or get_settings()
        self._packer = EvidencePacker()
        self._http_client = http_client
        self._on_demand_fetcher = on_demand_fetcher
        self._firecrawl_service = firecrawl_service
        self._firecrawl_config_store = firecrawl_config_store
        self._embed_scheduler = embed_scheduler

    def _schedule_embedding(self, document_ids: list[int]) -> None:
        if not document_ids or self._embed_scheduler is None:
            return
        try:
            self._embed_scheduler(list(document_ids))
        except Exception as exc:
            logger.warning("Scheduling auto-embedding failed: %s", exc)

    async def _get_firecrawl_service(self) -> FirecrawlLegalSearchService | None:
        if self._firecrawl_service is not None:
            return self._firecrawl_service if self._firecrawl_service.config.is_active else None
        pool = getattr(self._retriever, "_pool", None)
        if pool is None:
            return None
        store = self._firecrawl_config_store or FirecrawlConfigStore(self._settings)
        try:
            cfg = await store.get_async(pool)
        except Exception as exc:
            logger.warning("Firecrawl config unavailable: %s", exc)
            return None
        if not cfg.is_active:
            return None

        def _on_persisted(ids: list[int]) -> None:
            self._schedule_embedding(ids)

        self._firecrawl_service = FirecrawlLegalSearchService(
            pool, cfg, on_persisted=_on_persisted
        )
        return self._firecrawl_service

    async def _firecrawl_fill_gaps(
        self,
        gaps: list[str],
        topic_query: str,
    ) -> tuple[list[EvidenceItem], list[str], list[str], int]:
        """Run up to 3 concurrent Firecrawl searches for gap jurisdictions and load persisted docs."""
        service = await self._get_firecrawl_service()
        if service is None or not gaps:
            return [], [], [], 0
        ordered_gaps = [j for j in gaps if j != "US-FED"] + [j for j in gaps if j == "US-FED"]
        targets = ordered_gaps[:MAX_FIRECRAWL_QUERIES_PER_ANALYSIS]
        queries = [build_firecrawl_query(jur, topic_query) for jur in targets]
        outcomes = await asyncio.gather(
            *(
                service.search_and_persist(q, jurisdiction_hint=jur)
                for q, jur in zip(queries, targets)
            ),
            return_exceptions=True,
        )
        items: list[EvidenceItem] = []
        errors: list[str] = []
        new_docs = 0
        seen_ids: set[int] = set()
        for q, outcome in zip(queries, outcomes):
            if isinstance(outcome, BaseException):
                errors.append(f"Firecrawl search failed: {type(outcome).__name__}")
                logger.warning("Firecrawl search failed for %r: %s", q, outcome)
                continue
            if not isinstance(outcome, FirecrawlPersistOutcome):
                continue
            errors.extend(outcome.errors[:3])
            new_docs += outcome.inserted
            for doc_id in outcome.document_ids:
                if doc_id in seen_ids:
                    continue
                seen_ids.add(doc_id)
                try:
                    item = await self._retriever.get_document(doc_id)
                except Exception as exc:
                    logger.warning("Loading Firecrawl document %s failed: %s", doc_id, exc)
                    continue
                if item is None:
                    continue
                passage = best_matching_passage(item.full_text or item.summary, topic_query)
                items.append(
                    item.model_copy(
                        update={
                            "retrieval_mode": FIRECRAWL_RETRIEVAL_MODE,
                            "matched_chunk_text": passage or None,
                            "full_text": None,
                            "relevance_score": 0.05,
                        }
                    )
                )
        return items, queries, errors, new_docs

    async def _fetch_suggested_citations(
        self, suggested: list[str]
    ) -> tuple[list[EvidenceItem], list[str]]:
        """Resolve planner-suggested canonical federal citations via the official-source fetcher."""
        fetcher = self._get_on_demand_fetcher()
        if fetcher is None or not suggested:
            return [], []
        outcomes = await asyncio.gather(
            *(fetcher.resolve_or_fetch(cite) for cite in suggested),
            return_exceptions=True,
        )
        items: list[EvidenceItem] = []
        fetched: list[str] = []
        for cite, outcome in zip(suggested, outcomes):
            if isinstance(outcome, BaseException):
                logger.warning("Suggested citation fetch failed for %r: %s", cite, outcome)
                continue
            if not isinstance(outcome, OnDemandFetchResult) or not outcome.primary_items:
                continue
            items.extend(outcome.primary_items)
            fetched.append(outcome.citation)
            if outcome.fetched_from_source:
                self._schedule_embedding(
                    [it.evidence_id for it in outcome.primary_items + outcome.related_cases]
                )
        return items, fetched

    def _get_on_demand_fetcher(self) -> OnDemandLegalFetcher | None:
        if self._on_demand_fetcher is not None:
            return self._on_demand_fetcher
        if getattr(self._retriever, "_pool", None) is None:
            return None
        self._on_demand_fetcher = OnDemandLegalFetcher(
            self._retriever,
            settings=self._settings,
        )
        return self._on_demand_fetcher

    def _llm_endpoint_and_headers(self) -> tuple[str, str, dict[str, str]] | None:
        base_url = (self._settings.llm_api_base_url or "").strip().rstrip("/")
        model = (self._settings.llm_model or "").strip()
        api_key = (self._settings.llm_api_key or "").strip()
        if not (base_url and model):
            return None
        endpoint = (
            base_url
            if base_url.endswith("/chat/completions")
            else f"{base_url}/chat/completions"
        )
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return endpoint, model, headers

    async def _call_chat_llm(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.1,
        max_tokens: int | None = None,
    ) -> tuple[str | None, str | None, str | None]:
        """Call OpenAI-compatible chat completions. Returns (content, model_used, error_msg)."""
        cfg = self._llm_endpoint_and_headers()
        if cfg is None:
            return None, None, None
        endpoint, model, headers = cfg
        payload: dict[str, Any] = {
            "model": model,
            "temperature": temperature,
            "messages": messages,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens

        timeout = float(getattr(self._settings, "llm_timeout_seconds", 90.0))
        try:
            if self._http_client is not None:
                resp = await self._http_client.post(endpoint, headers=headers, json=payload)
            else:
                async with httpx.AsyncClient(timeout=timeout) as client:
                    resp = await client.post(endpoint, headers=headers, json=payload)
            if resp.status_code != 200:
                excerpt = resp.text[:300].strip()
                err = f"Chat LLM HTTP {resp.status_code}: {excerpt}"
                logger.warning(err)
                return None, model, err
            data = resp.json()
            choices = data.get("choices") or []
            if choices and isinstance(choices[0], dict):
                msg = choices[0].get("message") or {}
                content = str(msg.get("content") or "").strip()
                if content:
                    return content, model, None
            return None, model, "Chat LLM returned empty completion content."
        except Exception as exc:
            err = f"Chat LLM request failed: {exc}"
            logger.warning(err)
            return None, model, err

    async def _plan_research_query(
        self,
        question: str,
        *,
        history: list[ChatMessage] | None,
        explicit_jurisdictions: list[str] | None,
        use_llm: bool,
    ) -> ResearchQueryPlan:
        detected_lang = detect_response_language(question)
        regex_citations = extract_citations(question)
        heuristic_states = infer_jurisdictions_from_text(question)

        fallback_plan = ResearchQueryPlan(
            original_question=question,
            english_search_query=question,
            secondary_queries=[],
            extracted_citations=regex_citations,
            inferred_jurisdictions=list(explicit_jurisdictions)
            if explicit_jurisdictions
            else (["US-FED", *heuristic_states] if heuristic_states else ["US-FED"]),
            response_language=detected_lang,
            planner_used_llm=False,
        )

        if not use_llm or self._llm_endpoint_and_headers() is None:
            return fallback_plan

        history_lines: list[str] = []
        for turn in (history or [])[-4:]:
            snippet = " ".join(turn.content.split())[:350]
            history_lines.append(f"{turn.role.upper()}: {snippet}")
        history_block = "\n".join(history_lines)

        planner_messages = [
            {
                "role": "system",
                "content": (
                    "You are a U.S. legal search query planner for a PostgreSQL database of "
                    "English-language U.S. federal laws, 50-state laws, and federal/Supreme Court cases. "
                    "Given a user question (possibly in Vietnamese or English) and optional chat history, "
                    "output ONLY a strict JSON object with these keys:\n"
                    '- "english_search_query": short English legal search query (2-4 core terms; use OR between distinct topics because PostgreSQL websearch_to_tsquery ANDs space-separated words, e.g. "privacy OR administrative" instead of 6 required words)\n'
                    '- "secondary_queries": array of 1-2 short focused 2-3 word English legal sub-queries (e.g., ["consumer privacy", "administrative regulation"])\n'
                    '- "extracted_citations": array of any U.S. legal citations or docket numbers explicitly mentioned (e.g. "42 U.S.C. § 1983")\n'
                    '- "inferred_jurisdictions": array of jurisdiction codes relevant to the question ("US-FED" and/or 2-letter US state codes like "US-CA", "US-NY", "US-TX")\n'
                    '- "suggested_citations": array of AT MOST 2 canonical federal U.S. Code or C.F.R. section citations (format "5 U.S.C. § 553" or "29 C.F.R. § 1910.1200") that most directly govern the topic, ONLY when you are highly confident; otherwise []. These are used only to fetch the official text, never cited without it.\n'
                    '- "response_language": ISO code of the user question language ("vi" or "en")'
                ),
            },
            {
                "role": "user",
                "content": (
                    (f"Recent conversation context:\n{history_block}\n\n" if history_block else "")
                    + f"User question:\n{question}\n"
                    + (
                        f"User-selected jurisdictions: {', '.join(explicit_jurisdictions)}"
                        if explicit_jurisdictions
                        else "User-selected jurisdictions: AUTO"
                    )
                ),
            },
        ]

        raw_content, _, _ = await self._call_chat_llm(
            planner_messages, temperature=0.0, max_tokens=450
        )
        parsed = _extract_json_object(raw_content or "")
        if not parsed:
            return fallback_plan

        en_query = " ".join(str(parsed.get("english_search_query") or "").split())
        if not en_query:
            en_query = question

        sec_raw = parsed.get("secondary_queries")
        secondary: list[str] = []
        if isinstance(sec_raw, list):
            for s in sec_raw[:2]:
                cleaned = " ".join(str(s or "").split())
                if cleaned and cleaned.lower() != en_query.lower():
                    secondary.append(cleaned)

        cites: list[str] = list(regex_citations)
        if isinstance(parsed.get("extracted_citations"), list):
            for c in parsed["extracted_citations"]:
                cc = " ".join(str(c or "").split())
                if cc and cc not in cites:
                    cites.append(cc)

        inferred_jurs = (
            list(explicit_jurisdictions)
            if explicit_jurisdictions
            else _normalize_jurisdiction_list(parsed.get("inferred_jurisdictions"))
        )
        if not inferred_jurs:
            inferred_jurs = ["US-FED", *heuristic_states] if heuristic_states else ["US-FED"]
        elif "US-FED" not in inferred_jurs and not explicit_jurisdictions:
            inferred_jurs = ["US-FED", *inferred_jurs]

        lang = str(parsed.get("response_language") or detected_lang).strip().lower()
        if lang not in ("vi", "en"):
            lang = detected_lang

        suggested: list[str] = []
        seen_suggested = {
            p.canonical_citation
            for p in (parse_structured_federal_citation(c) for c in cites)
            if p is not None
        }
        raw_suggested = parsed.get("suggested_citations")
        if isinstance(raw_suggested, list):
            for raw_cite in raw_suggested:
                parsed_cite = parse_structured_federal_citation(
                    " ".join(str(raw_cite or "").split())
                )
                if parsed_cite is None or parsed_cite.canonical_citation in seen_suggested:
                    continue
                seen_suggested.add(parsed_cite.canonical_citation)
                suggested.append(parsed_cite.canonical_citation)
                if len(suggested) >= MAX_SUGGESTED_CITATIONS:
                    break

        return ResearchQueryPlan(
            original_question=question,
            english_search_query=en_query,
            secondary_queries=secondary,
            extracted_citations=cites,
            suggested_citations=suggested,
            inferred_jurisdictions=inferred_jurs,
            response_language=lang,
            planner_used_llm=True,
        )

    async def _synthesize_with_llm(
        self,
        question: str,
        pack: EvidencePack,
        *,
        plan: ResearchQueryPlan,
        history: list[ChatMessage] | None,
    ) -> tuple[str | None, str | None, str | None]:
        lang_instruction = (
            "Respond clearly in Vietnamese, while preserving exact U.S. legal citations, "
            "statute numbers, and official case names in their original English form "
            "(e.g., 42 U.S.C. § 1983, Cal. Civ. Code § 1798.100)."
            if plan.response_language == "vi"
            else "Respond clearly in English."
        )

        system_prompt = (
            "You are a rigorous U.S. legal research verification analyst. "
            "Answer STRICTLY using the retrieved U.S. statutory and case law evidence provided below. "
            "Rules:\n"
            "1. Cite supporting authorities inline using ONLY the exact bracketed handles present in the evidence "
            "(e.g., [E1], [E2]) alongside the official citation.\n"
            "2. For each cited [E#] authority, include the verified official Source URL from the evidence block "
            "(e.g., https://www.law.cornell.edu/... or https://www.ecfr.gov/... or https://www.govinfo.gov/...).\n"
            "3. NEVER invent, guess, or cite any [E#] handle, URL, or legal statute/case that is NOT in the provided evidence.\n"
            "4. If the retrieved evidence does not directly answer part of the question or a jurisdiction is missing, "
            "explicitly state that gap rather than speculating.\n"
            "5. Organize your answer cleanly in IRAC format: Issue (Vấn đề pháp lý), Governing Authorities (Cơ sở pháp lý & Án lệ), "
            "Analysis (Phân tích áp dụng), and Conclusion & Gaps (Kết luận & Giới hạn dữ liệu).\n"
            f"6. {lang_instruction}"
        )

        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        for turn in (history or [])[-4:]:
            messages.append(
                {
                    "role": turn.role,
                    "content": turn.content[:1500],
                }
            )
        messages.append(
            {
                "role": "user",
                "content": (
                    f"Legal Question:\n{question}\n\n"
                    f"English Search Query Used: {plan.english_search_query}\n"
                    f"Jurisdictions Searched: {', '.join(plan.inferred_jurisdictions)}\n\n"
                    f"{pack.formatted_context}\n\n"
                    "Provide a grounded, verifiable legal analysis using only the evidence above."
                ),
            }
        )
        return await self._call_chat_llm(messages, temperature=0.1)

    def _build_deterministic_brief(self, question: str, pack: EvidencePack) -> str:
        if not pack.entries:
            return (
                f"No matching U.S. statutes or judicial opinions were found for: '{question}'. "
                "Consider broadening jurisdiction filters or expanding corpus collection."
            )
        lines = [
            f"Research Question: {question}",
            f"Retrieved {pack.packed_count} controlling/persuasive authorities (mode: {pack.effective_search_mode}):",
        ]
        for entry in pack.entries[:10]:
            source_suffix = f" | Source: {entry.source_url}" if entry.source_url else ""
            lines.append(
                f"- {entry.handle} {entry.citation} ({entry.jurisdiction}, {entry.effective_or_decision_date.isoformat()}) "
                f"— {entry.title} [{entry.authority_group}]{source_suffix}"
            )
        return "\n".join(lines)

    async def analyze(
        self,
        question: str,
        *,
        jurisdictions: list[str] | None = None,
        doc_types: list[DocType] | None = None,
        search_mode: SearchMode = SearchMode.AUTO,
        semantic_weight: float = 0.5,
        max_tokens: int = 3500,
        per_branch_limit: int = 6,
        history: list[ChatMessage] | None = None,
        use_llm: bool = True,
        use_firecrawl: bool = True,
    ) -> LegalAnalysisBrief:
        t_total_start = time.perf_counter()

        # Validate explicit user jurisdictions if provided
        cleaned_explicit_jurs: list[str] | None = None
        if jurisdictions:
            cleaned_explicit_jurs = [validate_jurisdiction(j) for j in jurisdictions if j.strip()]
            cleaned_explicit_jurs = cleaned_explicit_jurs or None

        # Step 1: Plan & translate query (Vietnamese -> English legal keywords + citations + jurisdictions)
        t_plan_start = time.perf_counter()
        plan = await self._plan_research_query(
            question,
            history=history,
            explicit_jurisdictions=cleaned_explicit_jurs,
            use_llm=use_llm,
        )
        planning_ms = round((time.perf_counter() - t_plan_start) * 1000.0, 2)

        target_jurs = list(plan.inferred_jurisdictions) or ["US-FED"]
        state_jurs = [j for j in target_jurs if j != "US-FED"]
        allowed_doc_types = set(doc_types) if doc_types else {
            DocType.FEDERAL_LAW,
            DocType.STATE_LAW,
            DocType.CASE,
        }

        # Step 2: Parallel multi-branch PostgreSQL retrieval + on-demand official fetch
        t_ret_start = time.perf_counter()
        primary_q = plan.english_search_query
        extracted_cites = plan.extracted_citations[:4]
        cite_jur = target_jurs[0] if len(target_jurs) == 1 else None

        collected: list[EvidenceItem] = []
        effective_mode = "lexical"
        suggested_fetched: list[str] = []
        # Evidence ids of explicitly requested citations (user-extracted or planner-suggested);
        # only these citation hits prove a jurisdiction is covered in the sufficiency gate.
        anchor_ids: set[int] = set()

        # Step 2a: Citation Fast-Path + R1/R3 Guarded On-Demand Fetch
        cite_outcomes = (
            await asyncio.gather(
                *(
                    self._retriever.lookup_by_citation(
                        cite,
                        jurisdiction=cite_jur,
                        limit=4,
                        include_full_text=True,
                    )
                    for cite in extracted_cites
                ),
                return_exceptions=True,
            )
            if extracted_cites
            else []
        )

        parsed_cite_pairs: list[tuple[str, StructuredFederalCitation | None]] = []
        structured_cites_found: list[StructuredFederalCitation] = []
        for cite, outcome in zip(extracted_cites, cite_outcomes):
            if isinstance(outcome, Exception):
                logger.warning("Analyst citation lookup failed for %r: %s", cite, outcome)
            elif isinstance(outcome, list):
                collected.extend(outcome)
                anchor_ids.update(it.evidence_id for it in outcome)
            parsed_cite = parse_structured_federal_citation(cite)
            parsed_cite_pairs.append((cite, parsed_cite))
            if parsed_cite is not None:
                structured_cites_found.append(parsed_cite)

        step2a_db_exact_primary = any(
            _is_exact_primary_item(item, parsed_cite)
            for _, parsed_cite in parsed_cite_pairs
            if parsed_cite is not None
            for item in collected
        )

        if "US-FED" in target_jurs and DocType.FEDERAL_LAW in allowed_doc_types:
            missing_fetch_targets: list[str] = []
            seen_fetch_canonicals: set[str] = set()
            for cite, parsed_cite in parsed_cite_pairs:
                if parsed_cite is None:
                    continue
                has_exact = any(
                    _is_exact_primary_item(item, parsed_cite) for item in collected
                )
                if not has_exact and parsed_cite.canonical_citation not in seen_fetch_canonicals:
                    seen_fetch_canonicals.add(parsed_cite.canonical_citation)
                    missing_fetch_targets.append(cite)

            if missing_fetch_targets:
                fetcher = self._get_on_demand_fetcher()
                if fetcher is not None:
                    fetch_outcomes = await asyncio.gather(
                        *(
                            fetcher.resolve_or_fetch(cite)
                            for cite in missing_fetch_targets
                        ),
                        return_exceptions=True,
                    )
                    for fetch_outcome in fetch_outcomes:
                        if isinstance(fetch_outcome, Exception):
                            logger.warning(
                                "On-demand legal fetch failed cleanly: %s",
                                fetch_outcome,
                            )
                            continue
                        if isinstance(fetch_outcome, OnDemandFetchResult):
                            collected.extend(fetch_outcome.primary_items)
                            collected.extend(fetch_outcome.related_cases)
                            anchor_ids.update(
                                it.evidence_id for it in fetch_outcome.primary_items
                            )
                            if fetch_outcome.fetched_from_source:
                                self._schedule_embedding(
                                    [
                                        it.evidence_id
                                        for it in fetch_outcome.primary_items
                                        + fetch_outcome.related_cases
                                    ]
                                )

        # Step 2b: Direct-Citation Fast Path (< 50ms) vs Full Multi-Branch Retrieval
        all_cites_structured = bool(extracted_cites) and all(
            parsed_cite is not None for _, parsed_cite in parsed_cite_pairs
        )
        direct_text = _is_direct_citation_text(question, extracted_cites)
        is_direct_citation_query = (
            bool(structured_cites_found)
            and all_cites_structured
            and "US-FED" in target_jurs
            and not state_jurs
            and step2a_db_exact_primary
            and direct_text
        )

        has_step2a_cases = any(item.doc_type == DocType.CASE for item in collected)

        if is_direct_citation_query:
            primary_cite = structured_cites_found[0].canonical_citation
            fast_query: EvidenceQuery | None = None

            if search_mode == SearchMode.LEXICAL:
                if DocType.CASE in allowed_doc_types and not has_step2a_cases:
                    fast_query = EvidenceQuery(
                        q=primary_cite,
                        jurisdictions=["US-FED"],
                        doc_types=[DocType.CASE],
                        search_mode=SearchMode.LEXICAL,
                        semantic_weight=semantic_weight,
                        limit=per_branch_limit,
                    )
            else:
                embeddings_ready = False
                has_cached_vec = False
                get_embed_state = getattr(
                    self._retriever, "_get_embedding_state_async", None
                )
                if callable(get_embed_state):
                    try:
                        embed_state = await get_embed_state()
                        embeddings_ready = bool(
                            embed_state.config.is_configured
                            and embed_state.has_chunks
                            and embed_state.active_dim is not None
                            and embed_state.client is not None
                        )
                        if embeddings_ready and embed_state.client is not None:
                            cache_get = getattr(embed_state.client, "_cache_get", None)
                            has_cached_vec = callable(cache_get) and (
                                cache_get(primary_cite) is not None
                            )
                    except Exception as exc:
                        logger.debug("Embedding state check skipped: %s", exc)
                        embeddings_ready = False

                use_vector_mode = embeddings_ready and (
                    has_cached_vec
                    or search_mode in (SearchMode.HYBRID, SearchMode.SEMANTIC)
                )
                if use_vector_mode:
                    if DocType.CASE in allowed_doc_types and not has_step2a_cases:
                        single_doc_types: list[DocType] | None = [DocType.CASE]
                    elif DocType.FEDERAL_LAW in allowed_doc_types:
                        single_doc_types = [DocType.FEDERAL_LAW]
                    elif DocType.CASE in allowed_doc_types:
                        single_doc_types = [DocType.CASE]
                    else:
                        single_doc_types = list(allowed_doc_types)
                    fast_query = EvidenceQuery(
                        q=primary_cite,
                        jurisdictions=["US-FED"],
                        doc_types=single_doc_types,
                        search_mode=search_mode,
                        semantic_weight=semantic_weight,
                        limit=per_branch_limit,
                    )
                elif DocType.CASE in allowed_doc_types and not has_step2a_cases:
                    fast_query = EvidenceQuery(
                        q=primary_cite,
                        jurisdictions=["US-FED"],
                        doc_types=[DocType.CASE],
                        search_mode=SearchMode.LEXICAL,
                        semantic_weight=semantic_weight,
                        limit=per_branch_limit,
                    )

            if fast_query is not None:
                try:
                    outcome = await self._retriever.search(fast_query)
                    collected.extend(outcome.items)
                    if outcome.effective_search_mode != "lexical":
                        effective_mode = outcome.effective_search_mode
                except Exception as exc:
                    logger.warning("Analyst direct-citation search failed: %s", exc)

            # Populate cross_referenced_authorities in-memory, skipping extra_refs DB lookups
            referenced = list(plan.extracted_citations)
            seen_refs = set(referenced)
            for item in collected[:6]:
                for ref in item.provenance.get("citations_referenced") or []:
                    if ref not in seen_refs and len(referenced) < 4:
                        seen_refs.add(ref)
                        referenced.append(ref)
        else:
            effective_primary_q = (
                structured_cites_found[0].canonical_citation
                if (
                    direct_text
                    and all_cites_structured
                    and len(structured_cites_found) == 1
                    and "US-FED" in target_jurs
                    and not state_jurs
                )
                else primary_q
            )
            queries: list[EvidenceQuery] = []

            # Resolve planner-suggested canonical federal provisions concurrently (official text only).
            suggested_task: asyncio.Task[tuple[list[EvidenceItem], list[str]]] | None = None
            if (
                plan.suggested_citations
                and "US-FED" in target_jurs
                and DocType.FEDERAL_LAW in allowed_doc_types
            ):
                suggested_task = asyncio.create_task(
                    self._fetch_suggested_citations(
                        plan.suggested_citations[:MAX_SUGGESTED_CITATIONS]
                    )
                )
            if DocType.FEDERAL_LAW in allowed_doc_types and "US-FED" in target_jurs:
                queries.append(
                    EvidenceQuery(
                        q=effective_primary_q,
                        jurisdictions=["US-FED"],
                        doc_types=[DocType.FEDERAL_LAW],
                        search_mode=search_mode,
                        semantic_weight=semantic_weight,
                        limit=per_branch_limit,
                    )
                )
            if DocType.CASE in allowed_doc_types and "US-FED" in target_jurs:
                queries.append(
                    EvidenceQuery(
                        q=effective_primary_q,
                        jurisdictions=["US-FED"],
                        doc_types=[DocType.CASE],
                        search_mode=search_mode,
                        semantic_weight=semantic_weight,
                        limit=per_branch_limit,
                    )
                )
            if DocType.STATE_LAW in allowed_doc_types and state_jurs:
                if 2 <= len(state_jurs) <= MAX_PER_STATE_BRANCHES:
                    # One branch per state: a combined top-N is easily monopolised by one state,
                    # which starves the per-jurisdiction packer quota of candidates.
                    per_state_limit = max(4, -(-per_branch_limit // len(state_jurs)))
                    for state_jur in state_jurs:
                        queries.append(
                            EvidenceQuery(
                                q=primary_q,
                                jurisdictions=[state_jur],
                                doc_types=[DocType.STATE_LAW],
                                search_mode=search_mode,
                                semantic_weight=semantic_weight,
                                limit=per_state_limit,
                            )
                        )
                else:
                    queries.append(
                        EvidenceQuery(
                            q=primary_q,
                            jurisdictions=state_jurs,
                            doc_types=[DocType.STATE_LAW],
                            search_mode=search_mode,
                            semantic_weight=semantic_weight,
                            limit=per_branch_limit,
                        )
                    )

            # Run up to 2 secondary translated sub-queries across target_jurs (never None)
            for sec_q in plan.secondary_queries[:2]:
                queries.append(
                    EvidenceQuery(
                        q=sec_q,
                        jurisdictions=target_jurs,
                        doc_types=doc_types,
                        search_mode=search_mode,
                        semantic_weight=semantic_weight,
                        limit=max(3, per_branch_limit // 2),
                    )
                )

            if not queries:
                queries.append(
                    EvidenceQuery(
                        q=primary_q,
                        jurisdictions=target_jurs,
                        doc_types=doc_types,
                        search_mode=search_mode,
                        semantic_weight=semantic_weight,
                        limit=per_branch_limit,
                    )
                )

            search_outcomes = await asyncio.gather(
                *(self._retriever.search(q) for q in queries),
                return_exceptions=True,
            )
            if suggested_task is not None:
                try:
                    suggested_items, suggested_fetched = await suggested_task
                    collected.extend(suggested_items)
                    anchor_ids.update(it.evidence_id for it in suggested_items)
                except Exception as exc:
                    logger.warning("Suggested citation resolution failed cleanly: %s", exc)
            for outcome in search_outcomes:
                if isinstance(outcome, Exception):
                    logger.warning("Analyst retrieval sub-task failed: %s", outcome)
                    continue
                collected.extend(outcome.items)
                if outcome.effective_search_mode != "lexical":
                    effective_mode = outcome.effective_search_mode

            # Cross-verify up to 3 referenced citations surfaced in the initial hits
            referenced = list(plan.extracted_citations)
            seen_refs = set(referenced)
            for item in collected[:6]:
                for ref in item.provenance.get("citations_referenced") or []:
                    if ref not in seen_refs and len(referenced) < 4:
                        seen_refs.add(ref)
                        referenced.append(ref)

            extra_refs = [r for r in referenced if r not in plan.extracted_citations]
            if extra_refs:
                ref_outcomes = await asyncio.gather(
                    *(
                        self._retriever.lookup_by_citation(
                            ref, jurisdiction=cite_jur, limit=2
                        )
                        for ref in extra_refs
                    ),
                    return_exceptions=True,
                )
                for out in ref_outcomes:
                    if isinstance(out, list):
                        collected.extend(out)

        # Enforce R1 post-collection jurisdiction & doc_type guard
        target_jur_set = set(target_jurs)

        def _passes_guard(item: EvidenceItem) -> bool:
            return item.jurisdiction in target_jur_set and (
                bool(state_jurs) or item.doc_type != DocType.STATE_LAW
            )

        collected = [item for item in collected if _passes_guard(item)]

        # Step 2c: Sufficiency gate + Firecrawl instant legal web search for evidence gaps
        evidence_gaps = assess_jurisdiction_gaps(
            collected, target_jurs, plan.english_search_query, anchor_ids=anchor_ids
        )
        firecrawl_queries: list[str] = []
        firecrawl_errors: list[str] = []
        firecrawl_added = 0
        firecrawl_items: list[EvidenceItem] = []
        if evidence_gaps and use_firecrawl:
            try:
                (
                    firecrawl_items,
                    firecrawl_queries,
                    firecrawl_errors,
                    firecrawl_added,
                ) = await self._firecrawl_fill_gaps(evidence_gaps, plan.english_search_query)
            except Exception as exc:
                logger.warning("Firecrawl gap fill failed cleanly: %s", exc)
                firecrawl_errors.append(f"Firecrawl gap fill failed: {type(exc).__name__}")
            firecrawl_items = [
                item
                for item in firecrawl_items
                if _passes_guard(item) and item.doc_type in allowed_doc_types
            ]
            collected.extend(firecrawl_items)

        retrieval_ms = round((time.perf_counter() - t_ret_start) * 1000.0, 2)

        pack = self._packer.pack_items(
            collected,
            query_text=primary_q,
            effective_search_mode=effective_mode,
            max_tokens=max_tokens,
            elapsed_ms=retrieval_ms,
            target_jurisdictions=target_jurs,
        )

        # Step 3: Grounded IRAC Legal Synthesis + Citation Verification Audit
        t_syn_start = time.perf_counter()
        llm_conclusion: str | None = None
        llm_model_used: str | None = None
        llm_error: str | None = None
        if use_llm:
            llm_conclusion, llm_model_used, llm_error = await self._synthesize_with_llm(
                question, pack, plan=plan, history=history
            )
        synthesis_ms = round((time.perf_counter() - t_syn_start) * 1000.0, 2)

        if llm_conclusion is not None:
            conclusion = llm_conclusion
            synthesis_mode = "llm_synthesized"
        else:
            conclusion = self._build_deterministic_brief(question, pack)
            synthesis_mode = "deterministic_evidence_brief"

        citation_audit = audit_citations(conclusion, pack)
        total_ms = round((time.perf_counter() - t_total_start) * 1000.0, 2)

        return LegalAnalysisBrief(
            question=question,
            jurisdictions_analyzed=target_jurs,
            search_mode_used=effective_mode,
            synthesis_mode=synthesis_mode,
            conclusion=conclusion,
            evidence_pack=pack,
            cross_referenced_authorities=referenced,
            research_plan=plan,
            citation_audit=citation_audit,
            timing=AnalysisTiming(
                planning_ms=planning_ms,
                retrieval_ms=retrieval_ms,
                synthesis_ms=synthesis_ms,
                total_ms=total_ms,
            ),
            llm_model_used=llm_model_used,
            llm_error=llm_error,
            evidence_gaps=evidence_gaps,
            firecrawl_used=bool(firecrawl_queries),
            firecrawl_added_count=len(firecrawl_items),
            firecrawl_new_documents=firecrawl_added,
            firecrawl_queries=firecrawl_queries,
            firecrawl_errors=firecrawl_errors[:6],
            suggested_citations_fetched=suggested_fetched,
        )
