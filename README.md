# law-in-usa

US Federal, 50-State Law, and Historical/Latest Case Collection & Fast PostgreSQL + `pgvector` Hybrid Evidence Retrieval System.

`law-in-usa` collects US federal statutes/regulations, laws across all 50 US states (statutes, constitutions, regulations), and US Supreme Court & federal court opinions from public legal sources, persists deduplicated records and semantic vector chunks in PostgreSQL (`pgvector 0.8.7`), and exposes a sub-500ms lexical/semantic/hybrid retrieval engine via Python library, FastAPI REST API + Settings Web UI, Typer CLI, and Model Context Protocol (MCP) server.

---

## Architecture

1. **Streaming Multi-Agent Historical Collection (`src/law_usa/agents/`, `src/law_usa/sources/`)**
   - `FederalLawAgent`: collects US Code across multiple titles (`us_code`), Public Laws across Congresses (`public_law`), multi-part eCFR regulations (`cfr`), and multi-page Federal Register rules/EOs (`federal_register`).
   - `StateLawAgent`: collects all 50 US states via `OpenUSLawSource` (disk-cached Parquet archives covering `state_statute`, `state_constitution`, `state_regulation`), enriched by `StateStatuteSource` (`Public.Law`, `Onecle`, optional `OpenStates`) and `CornellStateRegulationSource`.
   - `CaseLawAgent`: collects historical & latest federal court opinions (`GovInfo USCOURTS`, 2020–2026+) and US Supreme Court slip opinions (`SCOTUS` Terms 18–25, 2018–2026).
   - `CollectionCoordinator`: streams normalized batches directly into PostgreSQL with per-source checkpoints and `ANALYZE` updates so tens of thousands of documents ingest with low memory footprint.

2. **PostgreSQL 16 + `pgvector 0.8.7` Storage (`migrations/001..003_*.sql`, `src/law_usa/db/`)**
   - `legal_documents`: `UNIQUE (jurisdiction, doc_type, canonical_id)` deduplication, SHA-256 `content_hash` change detection, generated `TSVECTOR` GIN index, `pg_trgm` GIN indexes, and functional B-tree citation indexes.
   - `legal_document_chunks`: legal-context-prefixed passage chunks with dynamic partial expression HNSW indexes (`vector(D)` for `D <= 2000`, `halfvec(D)` for `2000 < D <= 4000`) — supporting any external embedding model without dimension lock-in.
   - `embedding_config` & `embedding_jobs`: stores external provider URL, masked API key, model name, dimensions, and incremental backfill history.

3. **Hybrid Retrieval (`pgvector` + RRF) & AI Integration Kit (`src/law_usa/retrieval/`, `src/law_usa/ai/`, `src/law_usa/api/`)**
   - Supports `auto | lexical | semantic | hybrid` retrieval modes using **Reciprocal Rank Fusion (RRF)** and pgvector 0.8+ `hnsw.iterative_scan = 'relaxed_order'` inside a `400ms` statement timeout.
   - **Settings Web UI (`/settings`)**: enter your external Embedding **API Base URL**, **API Key**, and **Model Name**, test connectivity with automatic dimension detection, trigger embedding backfill, and test Hybrid Search live.
   - **AI Integration Kit**: `EvidencePacker` (`POST /v1/evidence/pack`), `LawUSAClient` / `AsyncLawUSAClient`, OpenAI / Gemini / LangGraph tool schemas, **MCP stdio server (`law-usa mcp`)**, and reference `LegalAnalystAgent`.

---

## Setup & PostgreSQL (`pgvector`) Provisioning

### 1. Install Virtual Environment & Package

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

### 2. Configure Environment

```bash
cp .env.example .env
```

Default `.env.example` binds PostgreSQL to host port **`5433`** (`postgresql://law_usa:law_usa_dev@localhost:5433/law_in_usa`) to avoid collisions with port `5432`.

### 3. Start PostgreSQL (`pgvector/pgvector:pg16`) & Apply Migrations

```bash
docker compose up -d postgres
.venv/bin/law-usa db migrate
```

If upgrading an older `postgres:16-alpine` container, run `./scripts/upgrade_pgvector.sh` to safely dump, switch to `pgvector/pgvector:pg16`, and restore without musl/glibc collation mismatches.

---

## Configuring Your External Embedding Provider (URL, API Key, Model)

You can configure any OpenAI-compatible embedding provider (OpenAI, Gemini OpenAI-compat, OpenRouter, Voyage Law-2, LiteLLM, vLLM, Ollama) in three ways:

### Option 1: Web Settings UI (Recommended)

Start the API server and open **`http://localhost:8000/settings`**:

```bash
.venv/bin/law-usa serve --host 0.0.0.0 --port 8000
```

Enter **API Base URL**, **API Key**, and **Model Name**, click **Test Connection & Detect Dim**, click **Save Configuration**, and trigger **Run Embedding Backfill**.

### Option 2: Interactive CLI

```bash
.venv/bin/law-usa embedding configure
# Or non-interactive:
.venv/bin/law-usa embedding configure \
  --url https://api.openai.com/v1 \
  --api-key "$YOUR_KEY" \
  --model text-embedding-3-small

.venv/bin/law-usa embedding test
.venv/bin/law-usa embedding backfill --batch-size 64
.venv/bin/law-usa embedding status
```

### Option 3: `.env` Environment Variables

Set `EMBEDDING_API_BASE_URL`, `EMBEDDING_API_KEY`, `EMBEDDING_MODEL`, and optional `EMBEDDING_DIMENSIONS` in `.env` (used automatically when database `embedding_config` is empty).

---

## Running Collection, Deep Historical Backfill & Scheduling

### Standard Incremental Collection

```bash
.venv/bin/law-usa collect --scope all --states ALL --limit-per-source 25
.venv/bin/law-usa stats
```

### Deep Historical Backfill (Tens of Thousands of Laws & Cases)

```bash
# Deep preset: 50-state statutes/constitutions/regulations + multi-title US Code/eCFR/FR/PLAW + SCOTUS 2018-2026 & USCOURTS 2020-2026
.venv/bin/law-usa backfill --profile deep
```

### Recurring Production Scheduler (CLI or Docker)

```bash
# Run one locked sync cycle (+ incremental embeddings if configured) and exit:
.venv/bin/law-usa schedule --once --scope all --limit-per-source 25 --embed-after-collect

# Run continuously on a daily 02:00 AM Vietnam time cron schedule:
.venv/bin/law-usa schedule --cron "0 2 * * *" --tz "Asia/Ho_Chi_Minh" --limit-per-source 25 --embed-after-collect

# Or spin up Postgres + FastAPI + Scheduler worker together via Docker Compose:
docker compose --profile app up -d --build
```

---

## Connecting AI Legal Analysis Pipelines

### 1. Direct Python Async Library (`AsyncLegalEvidenceRetriever` + `EvidencePacker`)

```python
import asyncio
from law_usa.ai import EvidencePacker, EvidencePackRequest, LegalAnalystAgent
from law_usa.config import get_settings
from law_usa.db.pool import create_async_pool
from law_usa.retrieval import AsyncLegalEvidenceRetriever, SearchMode

async def main() -> None:
    settings = get_settings()
    pool = create_async_pool(settings.database_url)
    await pool.open()
    try:
        retriever = AsyncLegalEvidenceRetriever(pool, settings=settings)
        pack = await EvidencePacker().pack_from_async_retriever(
            retriever,
            EvidencePackRequest(
                q="deprivation of constitutional rights under color of state law",
                jurisdictions=["US-FED", "US-CA"],
                search_mode=SearchMode.AUTO,  # uses hybrid RRF once embeddings are indexed
                max_tokens=3000,
            ),
        )
        print(pack.formatted_context)

        # Or run the multi-branch LegalAnalystAgent:
        brief = await LegalAnalystAgent(retriever, settings=settings).analyze(
            "What federal and California laws govern consumer privacy notice?",
            jurisdictions=["US-FED", "US-CA"],
        )
        print(brief.conclusion)
    finally:
        await pool.close()

asyncio.run(main())
```

### 2. FastAPI REST Endpoints & HTTP Client SDK (`LawUSAClient` / `AsyncLawUSAClient`)

Available endpoints:
- `GET /` & `GET /ask` — Interactive 2-pane **AI Legal Q&A & Citation Verification UI** powered by your `.env` Chat LLM (`LLM_API_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`)
- `GET /settings` — Web UI for Embedding URL/Key/Model, Backfill, and Hybrid Search Playground
- `GET /health` — PostgreSQL readiness check
- `GET /v1/ai/status` & `POST /v1/ai/analyze` — Bilingual query-translated legal analysis with automated `[E#]` citation audit
- `GET /v1/config/embedding` & `PUT /v1/config/embedding` & `POST /v1/config/embedding/test`
- `GET /v1/embeddings/status` & `POST /v1/embeddings/backfill`
- `POST /v1/evidence/search` & `GET /v1/evidence/search` (`search_mode=auto|lexical|semantic|hybrid`)
- `POST /v1/evidence/pack` — Authority-ordered, token-budgeted `[E1]` evidence bundle for LLM prompts
- `GET /v1/evidence/citation/{citation}` — Exact & trigram citation/docket lookup
- `GET /v1/evidence/documents/{document_id}` — Full document & provenance
- `GET /v1/evidence/stats` — 50-state & federal coverage breakdown

### 3. Model Context Protocol (MCP) Server & LLM Tool Schemas

Start the stdio MCP server for Claude, Antigravity, LangGraph, or custom MCP clients:

```bash
.venv/bin/law-usa mcp
```

Or export function-calling schemas directly in Python:

```python
from law_usa.ai import get_openai_tools, get_gemini_tools, get_langgraph_tools, LegalToolExecutor
```

---

## Testing & Latency Benchmarking

```bash
# Run full unit + PostgreSQL/pgvector integration suite (isolated law_in_usa_test DB):
.venv/bin/pytest -v

# Benchmark retrieval latency on populated law_in_usa DB (p95 < 500 ms target):
.venv/bin/python scripts/benchmark_retrieval.py
```
