from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field

from law_usa.agents.state_registry import STATE_REGISTRY
from law_usa.ai.packer import EvidencePack, EvidencePacker
from law_usa.config import Settings, get_settings
from law_usa.models import DocType, extract_citations, validate_jurisdiction
from law_usa.retrieval.retriever import (
    AsyncLegalEvidenceRetriever,
    EvidenceItem,
    EvidenceQuery,
    SearchMode,
)

logger = logging.getLogger(__name__)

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
    ) -> None:
        self._retriever = retriever
        self._settings = settings or get_settings()
        self._packer = EvidencePacker()
        self._http_client = http_client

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
            planner_messages, temperature=0.0, max_tokens=350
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

        return ResearchQueryPlan(
            original_question=question,
            english_search_query=en_query,
            secondary_queries=secondary,
            extracted_citations=cites,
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
            "2. NEVER invent, guess, or cite any [E#] handle or legal statute/case that is NOT in the provided evidence.\n"
            "3. If the retrieved evidence does not directly answer part of the question or a jurisdiction is missing, "
            "explicitly state that gap rather than speculating.\n"
            "4. Organize your answer cleanly in IRAC format: Issue (Vấn đề pháp lý), Governing Authorities (Cơ sở pháp lý & Án lệ), "
            "Analysis (Phân tích áp dụng), and Conclusion & Gaps (Kết luận & Giới hạn dữ liệu).\n"
            f"5. {lang_instruction}"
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
            lines.append(
                f"- {entry.handle} {entry.citation} ({entry.jurisdiction}, {entry.effective_or_decision_date.isoformat()}) "
                f"— {entry.title} [{entry.authority_group}]"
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

        # Step 2: Parallel multi-branch PostgreSQL retrieval
        t_ret_start = time.perf_counter()
        primary_q = plan.english_search_query
        queries: list[EvidenceQuery] = []

        if DocType.FEDERAL_LAW in allowed_doc_types and (
            not cleaned_explicit_jurs or "US-FED" in cleaned_explicit_jurs
        ):
            queries.append(
                EvidenceQuery(
                    q=primary_q,
                    jurisdictions=["US-FED"],
                    doc_types=[DocType.FEDERAL_LAW],
                    search_mode=search_mode,
                    semantic_weight=semantic_weight,
                    limit=per_branch_limit,
                )
            )
        if DocType.CASE in allowed_doc_types and (
            not cleaned_explicit_jurs or "US-FED" in cleaned_explicit_jurs
        ):
            queries.append(
                EvidenceQuery(
                    q=primary_q,
                    jurisdictions=["US-FED"],
                    doc_types=[DocType.CASE],
                    search_mode=search_mode,
                    semantic_weight=semantic_weight,
                    limit=per_branch_limit,
                )
            )
        if DocType.STATE_LAW in allowed_doc_types:
            if state_jurs:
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
            elif not cleaned_explicit_jurs:
                queries.append(
                    EvidenceQuery(
                        q=primary_q,
                        doc_types=[DocType.STATE_LAW],
                        search_mode=search_mode,
                        semantic_weight=semantic_weight,
                        limit=per_branch_limit,
                    )
                )

        # Also run up to 2 secondary translated sub-queries across target jurisdictions
        for sec_q in plan.secondary_queries[:2]:
            queries.append(
                EvidenceQuery(
                    q=sec_q,
                    jurisdictions=cleaned_explicit_jurs,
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
                    jurisdictions=cleaned_explicit_jurs,
                    doc_types=doc_types,
                    search_mode=search_mode,
                    semantic_weight=semantic_weight,
                    limit=per_branch_limit,
                )
            )

        search_coros = [self._retriever.search(q) for q in queries]
        cite_coros = [
            self._retriever.lookup_by_citation(cite, limit=3)
            for cite in plan.extracted_citations[:4]
        ]

        outcomes = await asyncio.gather(
            *search_coros, *cite_coros, return_exceptions=True
        )

        collected: list[EvidenceItem] = []
        effective_mode = "lexical"
        for outcome in outcomes:
            if isinstance(outcome, Exception):
                logger.warning("Analyst retrieval sub-task failed: %s", outcome)
                continue
            if isinstance(outcome, list):
                collected.extend(outcome)
            else:
                collected.extend(outcome.items)
                if outcome.effective_search_mode != "lexical":
                    effective_mode = outcome.effective_search_mode

        # Cross-verify up to 3 referenced citations surfaced in the initial hits
        referenced: list[str] = list(plan.extracted_citations)
        seen_refs: set[str] = set(referenced)
        for item in collected[:6]:
            for ref in item.provenance.get("citations_referenced") or []:
                if ref not in seen_refs and len(referenced) < 4:
                    seen_refs.add(ref)
                    referenced.append(ref)

        extra_refs = [r for r in referenced if r not in plan.extracted_citations]
        if extra_refs:
            ref_outcomes = await asyncio.gather(
                *(self._retriever.lookup_by_citation(ref, limit=2) for ref in extra_refs),
                return_exceptions=True,
            )
            for out in ref_outcomes:
                if isinstance(out, list):
                    collected.extend(out)

        retrieval_ms = round((time.perf_counter() - t_ret_start) * 1000.0, 2)

        pack = self._packer.pack_items(
            collected,
            query_text=primary_q,
            effective_search_mode=effective_mode,
            max_tokens=max_tokens,
            elapsed_ms=retrieval_ms,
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
        )
