from __future__ import annotations

import asyncio
import inspect
import json
import logging
from datetime import date
from pathlib import Path
from typing import Any

import typer
import uvicorn
from pydantic import BaseModel, ValidationError
from rich.console import Console
from rich.table import Table

from law_usa.config import Settings, get_settings
from law_usa.db.migrations import apply_migrations
from law_usa.db.pool import create_async_pool, create_sync_pool
from law_usa.embeddings.client import ExternalEmbeddingClient
from law_usa.embeddings.config_store import (
    EmbeddingConfigStore,
    EmbeddingConfigUpdate,
)
from law_usa.embeddings.indexer import EmbeddingIndexer, ensure_hnsw_index_sync
from law_usa.models import DocType
from law_usa.retrieval.retriever import (
    EvidenceQuery,
    LegalEvidenceRetriever,
    SearchMode,
)

app = typer.Typer(
    name="law-usa",
    help="US federal, 50-state law, and recent/historical case collection & fast PostgreSQL + pgvector retrieval CLI.",
    no_args_is_help=True,
)
db_app = typer.Typer(
    name="db",
    help="Database schema and migration commands.",
    no_args_is_help=True,
)
embedding_app = typer.Typer(
    name="embedding",
    help="Configure external embedding provider (URL, API Key, Model) and manage pgvector indexing.",
    no_args_is_help=True,
)
app.add_typer(db_app, name="db")
app.add_typer(embedding_app, name="embedding")
sync_app = typer.Typer(
    name="sync",
    help="Push the local legal corpus to a remote law-in-usa deployment over HTTPS.",
    no_args_is_help=True,
)
app.add_typer(sync_app, name="sync")

console = Console()
_VALID_SCOPES = frozenset({"all", "federal", "states", "cases"})
_BACKFILL_PROFILES: dict[str, dict[str, Any]] = {
    "medium": {
        "federal_limit": 100,
        "states_limit": 150,
        "cases_limit": 100,
        "federal_since": date(2022, 1, 1),
        "cases_since": date(2022, 1, 1),
    },
    "deep": {
        "federal_limit": 400,
        "states_limit": 650,
        "cases_limit": 250,
        "federal_since": date(2020, 1, 1),
        "cases_since": date(2020, 1, 1),
    },
}


def _configure_logging(settings: Settings) -> None:
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def _parse_iso_date(raw: str | None, option_name: str) -> date | None:
    if raw is None:
        return None
    try:
        return date.fromisoformat(raw.strip())
    except ValueError as exc:
        raise typer.BadParameter(
            f"{option_name} must be YYYY-MM-DD (got '{raw}')"
        ) from exc


def _parse_states_option(raw: str) -> list[str] | None:
    cleaned = raw.strip()
    if not cleaned or cleaned.upper() == "ALL":
        return None
    states = [token.strip().upper() for token in cleaned.split(",") if token.strip()]
    return states or None


@db_app.command("migrate")
def db_migrate() -> None:
    """Apply pending SQL migrations to the configured PostgreSQL database."""
    settings = get_settings()
    _configure_logging(settings)
    applied = apply_migrations(settings.database_url)
    if applied:
        console.print(
            f"[green]Applied {len(applied)} migration(s):[/green] {', '.join(applied)}"
        )
    else:
        console.print("[cyan]Database schema is already up to date.[/cyan]")


@app.command("collect")
def collect(
    scope: str = typer.Option(
        "all",
        "--scope",
        help="Collection scope: all, federal, states, or cases.",
    ),
    states: str = typer.Option(
        "ALL",
        "--states",
        help="Comma-separated 2-letter US state codes (e.g. CA,NY) or ALL.",
    ),
    limit_per_source: int = typer.Option(
        5,
        "--limit-per-source",
        min=1,
        help="Maximum records to collect per source adapter / state.",
    ),
    since: str | None = typer.Option(
        None,
        "--since",
        help="Only collect records on or after YYYY-MM-DD.",
    ),
    until: str | None = typer.Option(
        None,
        "--until",
        help="Only collect records on or before YYYY-MM-DD.",
    ),
    no_resume: bool = typer.Option(
        False,
        "--no-resume",
        help="Ignore saved checkpoints and collect without resuming.",
    ),
    all_state_files: bool = typer.Option(
        False,
        "--all-state-files",
        help="Read state statutes, constitutions, and regulations from Open US Law archives.",
    ),
    skip_existing: bool = typer.Option(
        False,
        "--skip-existing",
        help="Skip fetching remote detail/PDF payloads for already-ingested federal/case IDs.",
    ),
    batch_size: int = typer.Option(
        250,
        "--batch-size",
        min=1,
        max=5000,
        help="Streaming batch size for database upserts.",
    ),
    cache_dir: str | None = typer.Option(
        None,
        "--cache-dir",
        help="Optional local disk cache directory for large Parquet archives.",
    ),
    json_output: bool = typer.Option(
        False,
        "--json",
        help="Print collection run summary as JSON.",
    ),
) -> None:
    """Run the multi-agent collection pipeline against public US legal sources."""
    normalized_scope = scope.strip().lower()
    if normalized_scope not in _VALID_SCOPES:
        raise typer.BadParameter(
            f"Invalid --scope '{scope}'. Expected one of: {', '.join(sorted(_VALID_SCOPES))}"
        )

    since_date = _parse_iso_date(since, "--since")
    until_date = _parse_iso_date(until, "--until")
    parsed_states = _parse_states_option(states)

    settings = get_settings()
    _configure_logging(settings)

    from law_usa.agents.coordinator import CollectionCoordinator

    coordinator = CollectionCoordinator(settings)
    run_kwargs: dict[str, Any] = {
        "scope": normalized_scope,
        "states": parsed_states,
        "limit_per_source": limit_per_source,
        "since_date": since_date,
        "resume_from_checkpoint": not no_resume,
    }
    optional_kwargs: dict[str, Any] = {
        "until_date": until_date,
        "include_all_state_files": all_state_files,
        "cache_dir": Path(cache_dir) if cache_dir else None,
        "batch_size": batch_size,
        "skip_existing": skip_existing,
    }
    run_params = inspect.signature(coordinator.run).parameters
    for k, v in optional_kwargs.items():
        if k in run_params:
            run_kwargs[k] = v

    run_coro_or_result: Any = coordinator.run(**run_kwargs)
    if inspect.isawaitable(run_coro_or_result):
        result = asyncio.run(run_coro_or_result)
    else:
        result = run_coro_or_result

    if json_output:
        if isinstance(result, BaseModel):
            typer.echo(result.model_dump_json(indent=2))
        else:
            typer.echo(json.dumps(result, indent=2, default=str))
    else:
        console.print("[bold green]Collection finished[/bold green]")
        if isinstance(result, BaseModel):
            console.print(result.model_dump())
        else:
            console.print(result)

    status = getattr(result, "status", None)
    if status == "failed":
        raise typer.Exit(code=1)


@app.command("backfill")
def backfill(
    profile: str = typer.Option(
        "deep",
        "--profile",
        help="Backfill scale preset: medium (~8k docs) or deep (~30k+ docs).",
    ),
    states: str = typer.Option(
        "ALL",
        "--states",
        help="Comma-separated 2-letter US state codes or ALL.",
    ),
    states_limit: int | None = typer.Option(
        None,
        "--states-limit",
        min=1,
        help="Override records per state.",
    ),
    federal_limit: int | None = typer.Option(
        None,
        "--federal-limit",
        min=1,
        help="Override records per federal source.",
    ),
    cases_limit: int | None = typer.Option(
        None,
        "--cases-limit",
        min=1,
        help="Override records per case source.",
    ),
    since: str | None = typer.Option(
        None,
        "--since",
        help="Override earliest historical date YYYY-MM-DD.",
    ),
    until: str | None = typer.Option(
        None,
        "--until",
        help="Optional latest date YYYY-MM-DD.",
    ),
    json_output: bool = typer.Option(
        False,
        "--json",
        help="Emit combined backfill report as JSON.",
    ),
) -> None:
    """Run a streaming multi-phase deep historical backfill across federal, 50-state, and case sources."""
    prof_key = profile.strip().lower()
    if prof_key not in _BACKFILL_PROFILES:
        raise typer.BadParameter("Invalid --profile. Expected 'medium' or 'deep'.")
    preset = _BACKFILL_PROFILES[prof_key]

    override_since = _parse_iso_date(since, "--since")
    until_date = _parse_iso_date(until, "--until")
    parsed_states = _parse_states_option(states)
    settings = get_settings()
    _configure_logging(settings)

    from law_usa.agents.coordinator import CollectionCoordinator

    async def _run_all_phases() -> dict[str, Any]:
        coord = CollectionCoordinator(settings)
        reports: dict[str, Any] = {}

        if not json_output:
            console.print(
                f"[bold cyan]Phase 1/3:[/bold cyan] Backfilling 50-state laws "
                f"(limit={states_limit or preset['states_limit']}/state, all state files)..."
            )
        st_rep = await coord.run(
            scope="states",
            states=parsed_states,
            limit_per_source=states_limit or preset["states_limit"],
            since_date=override_since,
            until_date=until_date,
            resume_from_checkpoint=False,
            include_all_state_files=True,
            cache_dir=settings.data_cache_dir,
            batch_size=300,
        )
        reports["states"] = st_rep.model_dump(mode="json")

        if not json_output:
            console.print(
                f"[bold cyan]Phase 2/3:[/bold cyan] Backfilling US federal statutes, CFR, FR, Public Laws "
                f"(limit={federal_limit or preset['federal_limit']}/source)..."
            )
        fed_rep = await coord.run(
            scope="federal",
            limit_per_source=federal_limit or preset["federal_limit"],
            since_date=override_since or preset["federal_since"],
            until_date=until_date,
            resume_from_checkpoint=True,
            batch_size=250,
            skip_existing=True,
        )
        reports["federal"] = fed_rep.model_dump(mode="json")

        if not json_output:
            console.print(
                f"[bold cyan]Phase 3/3:[/bold cyan] Backfilling SCOTUS (2018-2026) & USCOURTS cases "
                f"(limit={cases_limit or preset['cases_limit']}/source)..."
            )
        case_rep = await coord.run(
            scope="cases",
            limit_per_source=cases_limit or preset["cases_limit"],
            since_date=override_since or preset["cases_since"],
            until_date=until_date,
            resume_from_checkpoint=True,
            batch_size=100,
            skip_existing=True,
        )
        reports["cases"] = case_rep.model_dump(mode="json")

        reports["totals"] = {
            "inserted": st_rep.inserted + fed_rep.inserted + case_rep.inserted,
            "updated": st_rep.updated + fed_rep.updated + case_rep.updated,
            "unchanged": st_rep.unchanged + fed_rep.unchanged + case_rep.unchanged,
            "errors": len(st_rep.errors) + len(fed_rep.errors) + len(case_rep.errors),
        }
        return reports

    summary = asyncio.run(_run_all_phases())
    if json_output:
        typer.echo(json.dumps(summary, indent=2))
    else:
        console.print("[bold green]Historical backfill completed![/bold green]")
        console.print(summary["totals"])


@embedding_app.command("configure")
def embedding_configure(
    url: str | None = typer.Option(
        None, "--url", help="External OpenAI-compatible Embedding API Base URL."
    ),
    api_key: str | None = typer.Option(
        None,
        "--api-key",
        help="Embedding provider API key (omit in interactive mode to be prompted safely).",
    ),
    model: str | None = typer.Option(
        None, "--model", help="Embedding model name (e.g. text-embedding-3-small)."
    ),
    dimensions: int | None = typer.Option(
        None,
        "--dimensions",
        min=64,
        max=4000,
        help="Optional explicit vector dimensions (auto-detected if tested).",
    ),
    batch_size: int = typer.Option(32, "--batch-size", min=1, max=256),
    timeout_seconds: float = typer.Option(60.0, "--timeout", min=5.0, max=300.0),
    test_after: bool = typer.Option(
        True,
        "--test/--no-test",
        help="Run a live probe after saving to verify connectivity and auto-detect dimensions.",
    ),
) -> None:
    """Configure external Embedding Provider (API Base URL, API Key, Model Name)."""
    resolved_url = url or typer.prompt(
        "Embedding API Base URL (e.g. https://api.openai.com/v1)"
    )
    resolved_model = model or typer.prompt(
        "Embedding Model Name (e.g. text-embedding-3-small)"
    )
    resolved_key = api_key
    if resolved_key is None and url is None:
        entered = typer.prompt(
            "API Key (leave blank for keyless local endpoint or to keep saved key)",
            default="",
            hide_input=True,
            show_default=False,
        )
        resolved_key = entered if entered != "" else None

    try:
        update = EmbeddingConfigUpdate(
            api_base_url=resolved_url,
            api_key=resolved_key,
            model_name=resolved_model,
            dimensions=dimensions,
            batch_size=batch_size,
            timeout_seconds=timeout_seconds,
        )
    except (ValidationError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc

    settings = get_settings()
    _configure_logging(settings)
    store = EmbeddingConfigStore(settings)
    pool = create_sync_pool(settings.database_url, min_size=1, max_size=2)
    try:
        saved = store.save_sync(pool, update)
        pub = saved.to_public()
        console.print(
            f"[green]Saved embedding configuration:[/green] "
            f"endpoint={pub.endpoint_url} | model={pub.model_name} | key={pub.api_key_masked or '(none)'}"
        )

        final_dim = saved.dimensions
        if test_after:
            client = ExternalEmbeddingClient(saved, max_retries=1)
            res = client.test_connection()
            if res.ok:
                console.print(
                    f"[green]Connection test PASSED[/green] "
                    f"(detected_dimensions={res.detected_dimensions}, latency={res.latency_ms} ms)"
                )
                if final_dim is None and res.detected_dimensions is not None:
                    final_dim = res.detected_dimensions
                    saved = store.save_sync(
                        pool,
                        EmbeddingConfigUpdate(
                            api_base_url=saved.api_base_url,
                            api_key=None,
                            model_name=saved.model_name,
                            dimensions=final_dim,
                            batch_size=saved.batch_size,
                            timeout_seconds=saved.timeout_seconds,
                        ),
                    )
            else:
                console.print(f"[yellow]Connection test failed:[/yellow] {res.error}")

        if final_dim is not None:
            with pool.connection() as conn:
                with conn.transaction():
                    idx_name = ensure_hnsw_index_sync(conn, saved.model_name, final_dim)
            console.print(f"[cyan]HNSW index ready:[/cyan] {idx_name}")
    finally:
        pool.close()


@embedding_app.command("test")
def embedding_test() -> None:
    """Test connectivity to the configured external embedding provider."""
    settings = get_settings()
    _configure_logging(settings)
    store = EmbeddingConfigStore(settings)
    pool = create_sync_pool(settings.database_url, min_size=1, max_size=2)
    try:
        cfg = store.get_sync(pool)
    finally:
        pool.close()

    if not cfg.is_configured:
        console.print(
            "[red]Embedding provider is not configured.[/red] Run `law-usa embedding configure` or open /settings."
        )
        raise typer.Exit(code=1)

    client = ExternalEmbeddingClient(cfg, max_retries=1)
    res = client.test_connection()
    if res.ok:
        console.print(
            f"[bold green]OK[/bold green] | endpoint={res.endpoint_url} | "
            f"model={res.model_name} | dimensions={res.detected_dimensions} | latency={res.latency_ms} ms"
        )
    else:
        console.print(f"[bold red]FAILED[/bold red] | {res.error}")
        raise typer.Exit(code=1)


@embedding_app.command("status")
def embedding_status(
    json_output: bool = typer.Option(False, "--json", help="Emit JSON status."),
) -> None:
    """Show external embedding configuration (masked) and pgvector indexing coverage."""
    settings = get_settings()
    _configure_logging(settings)
    pool = create_sync_pool(settings.database_url, min_size=1, max_size=2)
    try:
        indexer = EmbeddingIndexer(settings)
        status = indexer.get_status_sync(pool)
    finally:
        pool.close()

    if json_output:
        typer.echo(status.model_dump_json(indent=2))
        return

    table = Table(title="Embedding & pgvector Status")
    table.add_column("Field", style="cyan")
    table.add_column("Value")
    table.add_row("Configured", f"{status.config.is_configured} (source={status.config.source})")
    table.add_row("Endpoint URL", status.config.endpoint_url or "-")
    table.add_row("API Key", status.config.api_key_masked or "(none)")
    table.add_row("Model", status.active_model or "-")
    table.add_row("Dimensions", str(status.active_dimensions or "auto"))
    table.add_row(
        "Coverage",
        f"{status.embedded_documents}/{status.total_documents} docs ({status.pending_documents} pending) | {status.total_chunks} chunks",
    )
    table.add_row(
        "HNSW Index",
        f"{status.hnsw_index_name} ({'READY' if status.hnsw_index_exists else 'pending'})"
        if status.hnsw_index_name
        else "not created",
    )
    console.print(table)


@embedding_app.command("backfill")
def embedding_backfill(
    limit: int = typer.Option(
        0, "--limit", min=0, help="Max pending documents to embed (0 = all pending)."
    ),
    batch_size: int = typer.Option(
        32, "--batch-size", min=1, max=256, help="Documents fetched per DB batch."
    ),
    jurisdiction: list[str] | None = typer.Option(
        None, "--jurisdiction", "-j", help="Optional jurisdiction filter (repeatable)."
    ),
    doc_type: list[DocType] | None = typer.Option(
        None, "--doc-type", "-t", help="Optional doc_type filter (repeatable)."
    ),
    priority: bool = typer.Option(
        False, "--priority/--no-priority", help="Embed federal_law, then case, then state_law (newest first)."
    ),
    concurrency: int = typer.Option(1, "--concurrency", min=1, max=6),
    resilient: bool = typer.Option(
        False, "--resilient/--strict", help="Back off and continue on provider errors."
    ),
    json_output: bool = typer.Option(False, "--json"),
) -> None:
    """Incrementally chunk and embed pending legal documents into pgvector."""
    settings = get_settings()
    _configure_logging(settings)

    async def _run() -> Any:
        pool = create_async_pool(settings.database_url, min_size=1, max_size=4)
        await pool.open()
        try:
            indexer = EmbeddingIndexer(settings)
            return await indexer.backfill_async(
                pool,
                limit=limit,
                doc_batch_size=batch_size,
                jurisdictions=jurisdiction,
                doc_types=doc_type,
                priority_order=priority,
                concurrency=concurrency,
                resilient=resilient,
            )
        finally:
            await pool.close()

    report = asyncio.run(_run())
    if json_output:
        typer.echo(report.model_dump_json(indent=2))
    else:
        console.print("[bold green]Embedding backfill complete[/bold green]")
        console.print(report.model_dump())


@embedding_app.command("clear")
def embedding_clear() -> None:
    """Remove saved DB embedding_config (reverts to .env or unconfigured)."""
    settings = get_settings()
    store = EmbeddingConfigStore(settings)
    pool = create_sync_pool(settings.database_url, min_size=1, max_size=2)
    try:
        store.clear_sync(pool)
    finally:
        pool.close()
    console.print("[yellow]Cleared database embedding_config.[/yellow]")


@sync_app.command("push")
def sync_push(
    target_url: str = typer.Option(
        ..., "--target-url", help="Remote API base URL, e.g. https://example.trycloudflare.com"
    ),
    admin_token: str | None = typer.Option(
        None,
        "--admin-token",
        envvar="SYNC_ADMIN_TOKEN",
        help="Remote X-Admin-Token (defaults to SYNC_ADMIN_TOKEN, then local ADMIN_API_TOKEN). Never printed.",
        show_default=False,
    ),
    batch_size: int = typer.Option(250, "--batch-size", min=1, max=500),
    start_id: int = typer.Option(0, "--start-id", min=0, help="Resume after this local document id."),
    limit: int = typer.Option(0, "--limit", min=0, help="Max documents to push (0 = all)."),
    timeout: float = typer.Option(120.0, "--timeout", min=5.0),
    dry_run: bool = typer.Option(False, "--dry-run", help="Read + compress only; do not send."),
    json_output: bool = typer.Option(False, "--json"),
) -> None:
    """Stream local legal_documents to POST /v1/admin/documents/import (gzip, idempotent upsert)."""
    from law_usa.db.sync import CorpusSyncPusher, SyncPushError

    settings = get_settings()
    _configure_logging(settings)
    token = (admin_token or settings.admin_api_token or "").strip() or None
    pusher = CorpusSyncPusher(
        settings.database_url,
        target_url,
        token,
        batch_size=batch_size,
        timeout_seconds=timeout,
    )
    total = pusher.count_pending(start_id)
    if not json_output:
        console.print(
            f"[cyan]Pushing {total} documents (id > {start_id}) to {pusher.import_url} "
            f"in batches of {batch_size}{' (dry-run)' if dry_run else ''}...[/cyan]"
        )

    def _on_batch(batch: Any, rep: Any) -> None:
        if json_output:
            return
        rate = rep.sent / rep.elapsed_seconds if rep.elapsed_seconds else 0.0
        console.print(
            f"batch {batch.batch_index + 1}: ids {batch.first_id}-{batch.last_id} "
            f"sent={batch.sent} ins={batch.inserted} upd={batch.updated} "
            f"same={batch.unchanged} rej={batch.rejected} gz={batch.gzip_bytes // 1024}KB | "
            f"total {rep.sent}/{total} ({rate:.0f} docs/s)"
        )

    try:
        report = pusher.push(
            start_id=start_id, limit=limit, dry_run=dry_run, on_batch=_on_batch
        )
    except SyncPushError as exc:
        console.print(f"[red]Sync failed:[/red] {exc}")
        console.print("[yellow]Resume with --start-id set to the last successful batch id.[/yellow]")
        raise typer.Exit(code=1) from exc
    if json_output:
        typer.echo(report.model_dump_json(indent=2))
    else:
        console.print("[bold green]Sync complete[/bold green]")
        console.print(report.model_dump(exclude={"rejected_errors"}))
        if report.rejected_errors:
            console.print("[yellow]Rejected samples:[/yellow]")
            for err in report.rejected_errors[:10]:
                console.print(f"  - {err}")


@app.command("search")
def search(
    query: str | None = typer.Argument(
        None,
        help="Full-text, semantic, or citation query string.",
    ),
    jurisdiction: list[str] | None = typer.Option(
        None,
        "--jurisdiction",
        "-j",
        help="Filter by jurisdiction (repeatable, e.g. -j US-FED -j US-CA).",
    ),
    doc_type: list[DocType] | None = typer.Option(
        None,
        "--doc-type",
        "-t",
        help="Filter by doc_type (federal_law, state_law, case).",
    ),
    citation: str | None = typer.Option(
        None,
        "--citation",
        "-c",
        help="Filter by exact or fuzzy citation/docket.",
    ),
    date_from: str | None = typer.Option(
        None,
        "--date-from",
        help="Filter effective/decision date >= YYYY-MM-DD.",
    ),
    date_to: str | None = typer.Option(
        None,
        "--date-to",
        help="Filter effective/decision date <= YYYY-MM-DD.",
    ),
    mode: SearchMode = typer.Option(
        SearchMode.AUTO,
        "--mode",
        "-m",
        help="Search mode: auto, lexical, semantic, or hybrid.",
    ),
    semantic_weight: float = typer.Option(
        0.5,
        "--semantic-weight",
        min=0.0,
        max=1.0,
        help="Semantic weight in hybrid RRF fusion (0.0 to 1.0).",
    ),
    limit: int = typer.Option(
        10,
        "--limit",
        "-n",
        min=1,
        max=100,
        help="Maximum number of evidence items to return.",
    ),
    offset: int = typer.Option(
        0,
        "--offset",
        min=0,
        help="Pagination offset.",
    ),
    full_text: bool = typer.Option(
        False,
        "--full-text",
        help="Include full legal text in results.",
    ),
    json_output: bool = typer.Option(
        False,
        "--json",
        help="Emit search response as JSON.",
    ),
) -> None:
    """Search collected US laws and cases in PostgreSQL (lexical, semantic, or hybrid)."""
    parsed_from = _parse_iso_date(date_from, "--date-from")
    parsed_to = _parse_iso_date(date_to, "--date-to")

    try:
        ev_query = EvidenceQuery(
            q=query,
            citation=citation,
            jurisdictions=jurisdiction,
            doc_types=doc_type,
            date_from=parsed_from,
            date_to=parsed_to,
            search_mode=mode,
            semantic_weight=semantic_weight,
            limit=limit,
            offset=offset,
            include_full_text=full_text,
        )
    except (ValidationError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc

    settings = get_settings()
    _configure_logging(settings)
    pool = create_sync_pool(settings.database_url, min_size=1, max_size=2)
    try:
        retriever = LegalEvidenceRetriever(pool, settings=settings)
        response = retriever.search(ev_query)
    finally:
        pool.close()

    if json_output:
        typer.echo(response.model_dump_json(indent=2))
        return

    table = Table(
        title=(
            f"Legal Evidence Search ({response.count} results in {response.elapsed_ms:.2f} ms "
            f"| mode={response.effective_search_mode})"
        )
    )
    table.add_column("ID", style="dim", width=6)
    table.add_column("Jurisdiction", style="cyan", width=10)
    table.add_column("Type", width=12)
    table.add_column("Citation", style="green", width=24)
    table.add_column("Date", width=11)
    table.add_column("Score", justify="right", width=7)
    table.add_column("Title & Snippet")

    for item in response.items:
        table.add_row(
            str(item.evidence_id),
            item.jurisdiction,
            str(item.doc_type),
            item.citation,
            item.effective_or_decision_date.isoformat(),
            f"{item.relevance_score:.4f}",
            f"{item.title}\n[dim]{item.snippet}[/dim]",
        )

    console.print(table)


@app.command("stats")
def stats(
    json_output: bool = typer.Option(
        False,
        "--json",
        help="Emit coverage statistics as JSON.",
    ),
) -> None:
    """Display database coverage across US-FED, all 50 states, and recent cases."""
    settings = get_settings()
    _configure_logging(settings)
    pool = create_sync_pool(settings.database_url, min_size=1, max_size=2)
    try:
        retriever = LegalEvidenceRetriever(pool, settings=settings)
        coverage = retriever.get_coverage_stats()
    finally:
        pool.close()

    if json_output:
        typer.echo(coverage.model_dump_json(indent=2))
        return

    console.print(
        f"[bold]Total Documents:[/bold] {coverage.total_documents} | "
        f"[bold]US States Represented:[/bold] {coverage.states_represented}/{coverage.total_states}"
    )

    type_table = Table(title="Counts by Document Type")
    type_table.add_column("doc_type", style="cyan")
    type_table.add_column("Count", justify="right")
    for doc_type, count in coverage.by_doc_type.items():
        type_table.add_row(doc_type, str(count))
    console.print(type_table)

    subtype_table = Table(title="Counts by Document Subtype")
    subtype_table.add_column("doc_subtype", style="cyan")
    subtype_table.add_column("Count", justify="right")
    for subtype, count in coverage.by_doc_subtype.items():
        subtype_table.add_row(subtype, str(count))
    console.print(subtype_table)

    jur_table = Table(title="Counts by Jurisdiction")
    jur_table.add_column("Jurisdiction", style="green")
    jur_table.add_column("Count", justify="right")
    for jur, count in coverage.by_jurisdiction.items():
        jur_table.add_row(jur, str(count))
    console.print(jur_table)

    if coverage.missing_states:
        console.print(
            f"[yellow]Missing states ({len(coverage.missing_states)}):[/yellow] "
            + ", ".join(coverage.missing_states)
        )
    else:
        console.print("[green]All 50 US states are represented![/green]")

    if coverage.latest_runs:
        runs_table = Table(title="Latest Collection Runs")
        runs_table.add_column("Run ID", style="dim")
        runs_table.add_column("Status")
        runs_table.add_column("Started At")
        runs_table.add_column("Finished At")
        for run in coverage.latest_runs:
            runs_table.add_row(
                run.run_id,
                run.status,
                run.started_at.isoformat(),
                run.finished_at.isoformat() if run.finished_at else "-",
            )
        console.print(runs_table)


@app.command("schedule")
def schedule(
    cron: str = typer.Option(
        "0 2 * * *",
        "--cron",
        help="5-field cron schedule (default: daily at 02:00).",
    ),
    tz: str = typer.Option(
        "Asia/Ho_Chi_Minh",
        "--tz",
        help="IANA timezone name for cron schedule.",
    ),
    interval_hours: float | None = typer.Option(
        None,
        "--interval-hours",
        min=0.1,
        help="Optional fixed interval in hours (overrides --cron if specified).",
    ),
    scope: str = typer.Option("all", "--scope", help="all, federal, states, or cases."),
    states: str = typer.Option("ALL", "--states"),
    limit_per_source: int = typer.Option(25, "--limit-per-source", min=1),
    since: str | None = typer.Option(None, "--since"),
    all_state_files: bool = typer.Option(False, "--all-state-files"),
    embed_after_collect: bool = typer.Option(
        True,
        "--embed-after-collect/--no-embed-after-collect",
        help="Automatically embed new/updated docs when embedding provider is configured.",
    ),
    once: bool = typer.Option(
        False,
        "--once",
        help="Execute one locked sync cycle immediately and exit (ideal for external cron/automation).",
    ),
    run_immediately: bool = typer.Option(
        False,
        "--run-immediately",
        help="Run an immediate cycle before entering the recurring sleep loop.",
    ),
    json_output: bool = typer.Option(False, "--json"),
) -> None:
    """Run recurring (or one-shot locked) collection and incremental embedding updates."""
    normalized_scope = scope.strip().lower()
    if normalized_scope not in _VALID_SCOPES:
        raise typer.BadParameter(
            f"Invalid --scope '{scope}'. Expected one of: {', '.join(sorted(_VALID_SCOPES))}"
        )

    parsed_states = _parse_states_option(states)
    since_date = _parse_iso_date(since, "--since")
    settings = get_settings()
    _configure_logging(settings)

    from law_usa.scheduler import CollectionScheduler

    scheduler = CollectionScheduler(settings)
    if once:
        result = asyncio.run(
            scheduler.run_cycle(
                scope=normalized_scope,
                states=parsed_states,
                limit_per_source=limit_per_source,
                since_date=since_date,
                include_all_state_files=all_state_files,
                embed_after_collect=embed_after_collect,
            )
        )
        if json_output:
            typer.echo(result.model_dump_json(indent=2))
        else:
            console.print("[bold green]Scheduled cycle finished[/bold green]")
            console.print(result.model_dump(mode="json"))
        return

    asyncio.run(
        scheduler.run_forever(
            cron_expression=None if interval_hours is not None else cron,
            interval_hours=interval_hours,
            tz_name=tz,
            scope=normalized_scope,
            states=parsed_states,
            limit_per_source=limit_per_source,
            since_date=since_date,
            include_all_state_files=all_state_files,
            embed_after_collect=embed_after_collect,
            run_immediately=run_immediately,
        )
    )


@app.command("mcp")
def mcp_serve() -> None:
    """Start the Model Context Protocol (MCP) stdio server for AI agent integration."""
    settings = get_settings()
    _configure_logging(settings)
    from law_usa.ai.mcp_server import run_mcp_stdio_server

    run_mcp_stdio_server(settings)


@app.command("serve")
def serve(
    host: str = typer.Option("0.0.0.0", "--host", help="Bind host address."),
    port: int = typer.Option(8000, "--port", min=1, max=65535, help="Bind port."),
    reload: bool = typer.Option(False, "--reload", help="Enable auto-reload."),
) -> None:
    """Start the FastAPI evidence retrieval REST server and /settings Web UI."""
    settings = get_settings()
    _configure_logging(settings)
    uvicorn.run("law_usa.api.app:app", host=host, port=port, reload=reload)
