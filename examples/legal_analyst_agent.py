#!/usr/bin/env python3
"""Example: Connect an AI legal analysis workflow directly to law-in-usa PostgreSQL retrieval."""

from __future__ import annotations

import argparse
import asyncio

from law_usa.ai import LegalAnalystAgent
from law_usa.config import get_settings
from law_usa.db.pool import create_async_pool
from law_usa.retrieval import AsyncLegalEvidenceRetriever, SearchMode


async def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the reference LegalAnalystAgent against your PostgreSQL US law corpus."
    )
    parser.add_argument(
        "question",
        nargs="?",
        default="What federal and state standards govern administrative rulemaking notice and consumer privacy?",
        help="Legal question to research.",
    )
    parser.add_argument(
        "--jurisdictions",
        default="US-FED,US-CA",
        help="Comma-separated jurisdictions (e.g. US-FED,US-CA,US-NY).",
    )
    parser.add_argument(
        "--mode",
        default="auto",
        choices=["auto", "lexical", "semantic", "hybrid"],
        help="Retrieval search mode (default: auto).",
    )
    args = parser.parse_args()

    settings = get_settings()
    pool = create_async_pool(settings.database_url, min_size=1, max_size=4)
    await pool.open()
    try:
        retriever = AsyncLegalEvidenceRetriever(pool, settings=settings)
        agent = LegalAnalystAgent(retriever, settings=settings)
        jurs = [j.strip() for j in args.jurisdictions.split(",") if j.strip()]
        brief = await agent.analyze(
            args.question,
            jurisdictions=jurs,
            search_mode=SearchMode(args.mode),
        )
        print(f"=== Legal Analysis Brief ({brief.synthesis_mode} | mode={brief.search_mode_used}) ===\n")
        print(brief.conclusion)
        print("\n" + brief.evidence_pack.formatted_context)
    finally:
        await pool.close()


if __name__ == "__main__":
    asyncio.run(main())
