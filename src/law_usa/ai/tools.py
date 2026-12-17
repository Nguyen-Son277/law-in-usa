from __future__ import annotations

from datetime import date
from typing import Any

from law_usa.ai.packer import EvidencePacker, EvidencePackRequest
from law_usa.models import DocType
from law_usa.retrieval.retriever import (
    AsyncLegalEvidenceRetriever,
    EvidenceQuery,
    SearchMode,
)

_TOOL_SPECS: tuple[dict[str, Any], ...] = (
    {
        "name": "search_us_law",
        "description": (
            "Search U.S. federal laws, all 50 state laws, and recent federal/Supreme Court cases "
            "using hybrid semantic + full-text + citation retrieval over PostgreSQL."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "q": {
                    "type": "string",
                    "description": "Natural-language legal concept, issue, or keyword query.",
                },
                "citation": {
                    "type": "string",
                    "description": "Optional exact or fuzzy statutory/case citation or docket number.",
                },
                "jurisdictions": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Jurisdiction filters such as ['US-FED', 'US-CA', 'US-NY'].",
                },
                "doc_types": {
                    "type": "array",
                    "items": {
                        "type": "string",
                        "enum": ["federal_law", "state_law", "case"],
                    },
                    "description": "Optional document types to filter.",
                },
                "date_from": {
                    "type": "string",
                    "description": "Earliest effective/decision date (YYYY-MM-DD).",
                },
                "date_to": {
                    "type": "string",
                    "description": "Latest effective/decision date (YYYY-MM-DD).",
                },
                "search_mode": {
                    "type": "string",
                    "enum": ["auto", "lexical", "semantic", "hybrid"],
                    "description": "Retrieval mode (default 'auto' uses hybrid when pgvector embeddings are indexed).",
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of evidence items to return (1-50, default 10).",
                },
            },
        },
    },
    {
        "name": "lookup_legal_citation",
        "description": (
            "Look up a specific U.S. statutory, regulatory, or case citation or docket number "
            "(exact or fuzzy match, e.g. '42 U.S.C. § 1983' or '609 U.S. 1106')."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "citation": {
                    "type": "string",
                    "description": "Citation or docket string to look up.",
                },
                "jurisdiction": {
                    "type": "string",
                    "description": "Optional jurisdiction filter (e.g. 'US-FED' or 'US-CA').",
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum results (default 10).",
                },
                "include_full_text": {
                    "type": "boolean",
                    "description": "Include full legal text (default false).",
                },
            },
            "required": ["citation"],
        },
    },
    {
        "name": "get_legal_document",
        "description": "Fetch the complete full text and source provenance for a specific evidence_id.",
        "parameters": {
            "type": "object",
            "properties": {
                "document_id": {
                    "type": "integer",
                    "description": "Numeric evidence_id returned by search_us_law or lookup_legal_citation.",
                },
            },
            "required": ["document_id"],
        },
    },
    {
        "name": "pack_legal_evidence",
        "description": (
            "Retrieve, authority-rank, deduplicate, and format U.S. legal statutes and case excerpts "
            "into a citation-tagged [E1], [E2] prompt context pack within a token budget."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "q": {
                    "type": "string",
                    "description": "Legal research question or issue statement.",
                },
                "jurisdictions": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional jurisdictions (e.g. ['US-FED', 'US-TX']).",
                },
                "doc_types": {
                    "type": "array",
                    "items": {
                        "type": "string",
                        "enum": ["federal_law", "state_law", "case"],
                    },
                },
                "search_mode": {
                    "type": "string",
                    "enum": ["auto", "lexical", "semantic", "hybrid"],
                },
                "limit": {"type": "integer"},
                "max_tokens": {"type": "integer"},
            },
            "required": ["q"],
        },
    },
    {
        "name": "get_law_coverage_stats",
        "description": "Return current PostgreSQL corpus coverage across US-FED, all 50 US states, and cases.",
        "parameters": {
            "type": "object",
            "properties": {},
        },
    },
)


def get_openai_tools() -> list[dict[str, Any]]:
    """Return OpenAI / OpenAI-compatible Chat Completions tool schemas."""
    return [
        {
            "type": "function",
            "function": {
                "name": spec["name"],
                "description": spec["description"],
                "parameters": spec["parameters"],
            },
        }
        for spec in _TOOL_SPECS
    ]


def get_gemini_tools() -> list[dict[str, Any]]:
    """Return Google Gemini function_declarations schema list."""
    return [
        {
            "name": spec["name"],
            "description": spec["description"],
            "parameters": spec["parameters"],
        }
        for spec in _TOOL_SPECS
    ]


class LegalToolExecutor:
    """Dispatches LLM tool calls against AsyncLegalEvidenceRetriever."""

    def __init__(self, retriever: AsyncLegalEvidenceRetriever) -> None:
        self._retriever = retriever
        self._packer = EvidencePacker()

    async def execute(
        self, tool_name: str, arguments: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        args = dict(arguments or {})

        if tool_name == "search_us_law":
            doc_types = (
                [DocType(dt) for dt in args["doc_types"]]
                if args.get("doc_types")
                else None
            )
            query = EvidenceQuery(
                q=args.get("q"),
                citation=args.get("citation"),
                jurisdictions=args.get("jurisdictions"),
                doc_types=doc_types,
                date_from=date.fromisoformat(args["date_from"])
                if args.get("date_from")
                else None,
                date_to=date.fromisoformat(args["date_to"])
                if args.get("date_to")
                else None,
                search_mode=SearchMode(args.get("search_mode", "auto")),
                limit=int(args.get("limit", 10)),
            )
            res = await self._retriever.search(query)
            return res.model_dump(mode="json")

        if tool_name == "lookup_legal_citation":
            items = await self._retriever.lookup_by_citation(
                str(args["citation"]),
                jurisdiction=args.get("jurisdiction"),
                limit=int(args.get("limit", 10)),
                include_full_text=bool(args.get("include_full_text", False)),
            )
            return {
                "citation": str(args["citation"]),
                "count": len(items),
                "items": [it.model_dump(mode="json") for it in items],
            }

        if tool_name == "get_legal_document":
            doc = await self._retriever.get_document(int(args["document_id"]))
            if doc is None:
                return {"found": False, "document": None}
            return {"found": True, "document": doc.model_dump(mode="json")}

        if tool_name == "pack_legal_evidence":
            doc_types = (
                [DocType(dt) for dt in args["doc_types"]]
                if args.get("doc_types")
                else None
            )
            req = EvidencePackRequest(
                q=args.get("q"),
                jurisdictions=args.get("jurisdictions"),
                doc_types=doc_types,
                search_mode=SearchMode(args.get("search_mode", "auto")),
                limit=int(args.get("limit", 15)),
                max_tokens=int(args.get("max_tokens", 3000)),
            )
            pack = await self._packer.pack_from_async_retriever(self._retriever, req)
            return pack.model_dump(mode="json")

        if tool_name == "get_law_coverage_stats":
            stats = await self._retriever.get_coverage_stats()
            return stats.model_dump(mode="json")

        raise ValueError(f"Unknown legal tool: '{tool_name}'")


def get_langgraph_tools(retriever: AsyncLegalEvidenceRetriever) -> list[Any]:
    """Build LangChain / LangGraph StructuredTool wrappers (lazy-imports langchain_core)."""
    try:
        from langchain_core.tools import StructuredTool
    except ImportError as exc:
        raise ImportError(
            "langchain-core is required for get_langgraph_tools(). Install with `pip install langchain-core`."
        ) from exc

    executor = LegalToolExecutor(retriever)

    async def _search_us_law(
        q: str | None = None,
        citation: str | None = None,
        jurisdictions: list[str] | None = None,
        doc_types: list[str] | None = None,
        search_mode: str = "auto",
        limit: int = 10,
    ) -> dict[str, Any]:
        return await executor.execute(
            "search_us_law",
            {
                "q": q,
                "citation": citation,
                "jurisdictions": jurisdictions,
                "doc_types": doc_types,
                "search_mode": search_mode,
                "limit": limit,
            },
        )

    async def _lookup_legal_citation(
        citation: str,
        jurisdiction: str | None = None,
        limit: int = 10,
        include_full_text: bool = False,
    ) -> dict[str, Any]:
        return await executor.execute(
            "lookup_legal_citation",
            {
                "citation": citation,
                "jurisdiction": jurisdiction,
                "limit": limit,
                "include_full_text": include_full_text,
            },
        )

    async def _get_legal_document(document_id: int) -> dict[str, Any]:
        return await executor.execute(
            "get_legal_document", {"document_id": document_id}
        )

    async def _pack_legal_evidence(
        q: str,
        jurisdictions: list[str] | None = None,
        doc_types: list[str] | None = None,
        search_mode: str = "auto",
        limit: int = 15,
        max_tokens: int = 3000,
    ) -> dict[str, Any]:
        return await executor.execute(
            "pack_legal_evidence",
            {
                "q": q,
                "jurisdictions": jurisdictions,
                "doc_types": doc_types,
                "search_mode": search_mode,
                "limit": limit,
                "max_tokens": max_tokens,
            },
        )

    async def _get_law_coverage_stats() -> dict[str, Any]:
        return await executor.execute("get_law_coverage_stats", {})

    return [
        StructuredTool.from_function(
            coroutine=_search_us_law,
            name="search_us_law",
            description=_TOOL_SPECS[0]["description"],
        ),
        StructuredTool.from_function(
            coroutine=_lookup_legal_citation,
            name="lookup_legal_citation",
            description=_TOOL_SPECS[1]["description"],
        ),
        StructuredTool.from_function(
            coroutine=_get_legal_document,
            name="get_legal_document",
            description=_TOOL_SPECS[2]["description"],
        ),
        StructuredTool.from_function(
            coroutine=_pack_legal_evidence,
            name="pack_legal_evidence",
            description=_TOOL_SPECS[3]["description"],
        ),
        StructuredTool.from_function(
            coroutine=_get_law_coverage_stats,
            name="get_law_coverage_stats",
            description=_TOOL_SPECS[4]["description"],
        ),
    ]
