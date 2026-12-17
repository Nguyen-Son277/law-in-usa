#!/usr/bin/env python3
"""Benchmark PostgreSQL legal evidence retrieval latency against populated database."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from dataclasses import dataclass
from typing import Callable

from rich.console import Console
from rich.table import Table

from law_usa.config import Settings
from law_usa.db.pool import create_sync_pool
from law_usa.embeddings.indexer import EmbeddingIndexer
from law_usa.models import DocType
from law_usa.retrieval.retriever import (
    EvidenceQuery,
    LegalEvidenceRetriever,
    SearchMode,
)


@dataclass(frozen=True)
class BenchmarkCase:
    name: str
    fn: Callable[[], int]


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return sorted_values[lower]
    fraction = rank - lower
    return sorted_values[lower] + fraction * (sorted_values[upper] - sorted_values[lower])


def _summarize_latencies(latencies_ms: list[float]) -> dict[str, float]:
    ordered = sorted(latencies_ms)
    return {
        "count": len(ordered),
        "min_ms": round(ordered[0], 3),
        "mean_ms": round(statistics.fmean(ordered), 3),
        "p50_ms": round(_percentile(ordered, 50.0), 3),
        "p95_ms": round(_percentile(ordered, 95.0), 3),
        "p99_ms": round(_percentile(ordered, 99.0), 3),
        "max_ms": round(ordered[-1], 3),
    }


def _make_fuzzy_citation(citation: str) -> str:
    cleaned = citation.replace("§", "").replace(",", "").strip()
    if len(cleaned) > 6:
        return f"{cleaned[:-2]}{cleaned[-1]}"
    return cleaned or citation


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark legal evidence retrieval queries and verify p95 < 500ms."
    )
    parser.add_argument(
        "--database-url",
        default=None,
        help="PostgreSQL connection URL (defaults to Settings().database_url).",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=10,
        help="Number of timed iterations per query category (default: 10).",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=5,
        help="Number of warmup rounds before timing (default: 5).",
    )
    parser.add_argument(
        "--threshold-ms",
        type=float,
        default=500.0,
        help="Maximum allowed p95 latency in milliseconds (default: 500.0).",
    )
    parser.add_argument(
        "--include-hybrid",
        action="store_true",
        help="Include hybrid RRF query benchmark if embeddings are configured and indexed.",
    )
    args = parser.parse_args()

    settings = Settings()
    db_url = args.database_url or settings.database_url
    console = Console()

    pool = create_sync_pool(db_url, min_size=1, max_size=4)
    try:
        retriever = LegalEvidenceRetriever(pool, settings=settings)
        stats = retriever.get_coverage_stats()
        if stats.total_documents == 0:
            console.print(
                "[red]ERROR: legal_documents table is empty. Run `law-usa collect` before benchmarking.[/red]"
            )
            return 1

        with pool.connection() as conn:
            cite_row = conn.execute(
                "SELECT citation FROM legal_documents ORDER BY id ASC LIMIT 1"
            ).fetchone()
            state_row = conn.execute(
                "SELECT jurisdiction FROM legal_documents "
                "WHERE doc_type = 'state_law' AND jurisdiction <> 'US-FED' "
                "ORDER BY id ASC LIMIT 1"
            ).fetchone()

        sample_citation = str(cite_row[0]) if cite_row else "42 U.S.C. § 1983"
        fuzzy_citation = _make_fuzzy_citation(sample_citation)
        sample_state = str(state_row[0]) if state_row else "US-CA"

        cases = [
            BenchmarkCase(
                name="keyword_topic_lookup",
                fn=lambda: retriever.search(
                    EvidenceQuery(
                        q="regulation OR statute OR rights",
                        search_mode=SearchMode.LEXICAL,
                        limit=20,
                    )
                ).count,
            ),
            BenchmarkCase(
                name="exact_citation_lookup",
                fn=lambda: len(retriever.lookup_by_citation(sample_citation, limit=10)),
            ),
            BenchmarkCase(
                name="fuzzy_citation_lookup",
                fn=lambda: len(retriever.lookup_by_citation(fuzzy_citation, limit=10)),
            ),
            BenchmarkCase(
                name="state_specific_law_lookup",
                fn=lambda: retriever.search(
                    EvidenceQuery(
                        q="section OR rule OR regulation",
                        jurisdictions=[sample_state],
                        doc_types=[DocType.STATE_LAW],
                        search_mode=SearchMode.LEXICAL,
                        limit=20,
                    )
                ).count,
            ),
            BenchmarkCase(
                name="recent_case_lookup",
                fn=lambda: retriever.search(
                    EvidenceQuery(
                        doc_types=[DocType.CASE],
                        search_mode=SearchMode.LEXICAL,
                        limit=20,
                    )
                ).count,
            ),
            BenchmarkCase(
                name="filtered_multi_jurisdiction_search",
                fn=lambda: retriever.search(
                    EvidenceQuery(
                        q="court OR federal OR state",
                        jurisdictions=["US-FED", sample_state],
                        search_mode=SearchMode.LEXICAL,
                        limit=20,
                    )
                ).count,
            ),
        ]

        if args.include_hybrid:
            emb_status = EmbeddingIndexer(settings).get_status_sync(pool)
            if emb_status.config.is_configured and emb_status.total_chunks > 0:
                cases.append(
                    BenchmarkCase(
                        name="hybrid_rrf_pgvector_search",
                        fn=lambda: retriever.search(
                            EvidenceQuery(
                                q="deprivation of constitutional rights under state law",
                                search_mode=SearchMode.HYBRID,
                                limit=20,
                            )
                        ).count,
                    )
                )

        for _ in range(max(1, args.warmup)):
            for case in cases:
                case.fn()

        per_case_latencies: dict[str, list[float]] = {case.name: [] for case in cases}
        per_case_hits: dict[str, int] = {case.name: 0 for case in cases}
        all_latencies: list[float] = []

        for _ in range(max(1, args.iterations)):
            for case in cases:
                t0 = time.perf_counter()
                hits = case.fn()
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                per_case_latencies[case.name].append(elapsed_ms)
                per_case_hits[case.name] = hits
                all_latencies.append(elapsed_ms)

        overall_summary = _summarize_latencies(all_latencies)
        per_case_summary = {
            name: {
                **_summarize_latencies(vals),
                "last_result_count": per_case_hits[name],
            }
            for name, vals in per_case_latencies.items()
        }

        table = Table(
            title=(
                f"Retrieval Benchmark ({stats.total_documents} docs, "
                f"{stats.states_represented}/50 states, {len(all_latencies)} timed queries)"
            )
        )
        table.add_column("Query Category", style="cyan")
        table.add_column("Hits", justify="right")
        table.add_column("p50 (ms)", justify="right")
        table.add_column("p95 (ms)", justify="right", style="bold")
        table.add_column("p99 (ms)", justify="right")
        table.add_column("Max (ms)", justify="right")

        for name, metrics in per_case_summary.items():
            table.add_row(
                name,
                str(metrics["last_result_count"]),
                f"{metrics['p50_ms']:.2f}",
                f"{metrics['p95_ms']:.2f}",
                f"{metrics['p99_ms']:.2f}",
                f"{metrics['max_ms']:.2f}",
            )

        table.add_row(
            "OVERALL",
            "-",
            f"{overall_summary['p50_ms']:.2f}",
            f"{overall_summary['p95_ms']:.2f}",
            f"{overall_summary['p99_ms']:.2f}",
            f"{overall_summary['max_ms']:.2f}",
            style="bold green" if overall_summary["p95_ms"] < args.threshold_ms else "bold red",
        )
        console.print(table)

        report = {
            "total_documents": stats.total_documents,
            "states_represented": stats.states_represented,
            "threshold_ms": args.threshold_ms,
            "sample_citation": sample_citation,
            "sample_state": sample_state,
            "overall": overall_summary,
            "queries": per_case_summary,
        }
        print(json.dumps(report, indent=2))

        if overall_summary["p95_ms"] >= args.threshold_ms:
            console.print(
                f"[red]FAIL: overall p95 ({overall_summary['p95_ms']:.2f} ms) >= {args.threshold_ms:.2f} ms[/red]"
            )
            return 1
        return 0
    finally:
        pool.close()


if __name__ == "__main__":
    raise SystemExit(main())
