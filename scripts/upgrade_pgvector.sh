#!/usr/bin/env bash
set -euo pipefail

# Safely migrate PostgreSQL from postgres:16-alpine (musl) to pgvector/pgvector:pg16 (glibc)
# using logical pg_dump/restore to avoid musl->glibc collation version mismatches.

CONTAINER_NAME="${CONTAINER_NAME:-law_in_usa_postgres}"
PG_USER="${POSTGRES_USER:-law_usa}"
PG_DB="${POSTGRES_DB:-law_in_usa}"
PG_TEST_DB="${POSTGRES_TEST_DB:-law_in_usa_test}"
BACKUP_DIR="${BACKUP_DIR:-backups}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
BACKUP_FILE="${BACKUP_DIR}/${PG_DB}_pre_pgvector_${TIMESTAMP}.sql"

mkdir -p "${BACKUP_DIR}"

CURRENT_IMAGE="$(docker inspect -f '{{.Config.Image}}' "${CONTAINER_NAME}" 2>/dev/null || true)"
echo "[upgrade_pgvector] Current container image: ${CURRENT_IMAGE:-<none>}"

if [[ "${CURRENT_IMAGE}" == pgvector/pgvector:* ]]; then
    echo "[upgrade_pgvector] Already running ${CURRENT_IMAGE}. Ensuring extension and migrations..."
    docker exec "${CONTAINER_NAME}" psql -U "${PG_USER}" -d "${PG_DB}" -c "CREATE EXTENSION IF NOT EXISTS vector;"
    exit 0
fi

if [[ -n "${CURRENT_IMAGE}" ]]; then
    echo "[upgrade_pgvector] Backing up ${PG_DB} from ${CONTAINER_NAME} -> ${BACKUP_FILE}"
    docker exec "${CONTAINER_NAME}" pg_dump -U "${PG_USER}" -d "${PG_DB}" --clean --if-exists --no-owner > "${BACKUP_FILE}"
    echo "[upgrade_pgvector] Backup size: $(wc -c < "${BACKUP_FILE}") bytes"

    echo "[upgrade_pgvector] Stopping old container ${CONTAINER_NAME}..."
    docker compose down
fi

echo "[upgrade_pgvector] Starting pgvector/pgvector:pg16 container..."
docker compose up -d postgres

echo "[upgrade_pgvector] Waiting for PostgreSQL healthcheck..."
for i in $(seq 1 40); do
    if docker exec "${CONTAINER_NAME}" pg_isready -U "${PG_USER}" -d "${PG_DB}" >/dev/null 2>&1; then
        break
    fi
    sleep 1
done

if [[ -f "${BACKUP_FILE}" ]] && [[ -s "${BACKUP_FILE}" ]]; then
    echo "[upgrade_pgvector] Restoring ${BACKUP_FILE} into ${PG_DB}..."
    docker exec -i "${CONTAINER_NAME}" psql -U "${PG_USER}" -d "${PG_DB}" -v ON_ERROR_STOP=1 < "${BACKUP_FILE}" >/dev/null
    echo "[upgrade_pgvector] Restore completed."
fi

echo "[upgrade_pgvector] Creating test database ${PG_TEST_DB} if missing..."
docker exec "${CONTAINER_NAME}" psql -U "${PG_USER}" -d postgres -tc \
    "SELECT 1 FROM pg_database WHERE datname = '${PG_TEST_DB}'" | grep -q 1 || \
    docker exec "${CONTAINER_NAME}" psql -U "${PG_USER}" -d postgres -c "CREATE DATABASE \"${PG_TEST_DB}\";"

echo "[upgrade_pgvector] Enabling vector extension and verifying version..."
docker exec "${CONTAINER_NAME}" psql -U "${PG_USER}" -d "${PG_DB}" -c "CREATE EXTENSION IF NOT EXISTS vector;"
docker exec "${CONTAINER_NAME}" psql -U "${PG_USER}" -d "${PG_TEST_DB}" -c "CREATE EXTENSION IF NOT EXISTS vector;"
docker exec "${CONTAINER_NAME}" psql -U "${PG_USER}" -d "${PG_DB}" -c \
    "SELECT extname, extversion FROM pg_extension WHERE extname IN ('pg_trgm', 'vector') ORDER BY extname;"
docker exec "${CONTAINER_NAME}" psql -U "${PG_USER}" -d "${PG_DB}" -c \
    "SELECT COUNT(*) AS preserved_documents FROM legal_documents;"
