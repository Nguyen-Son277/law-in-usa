FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MIGRATIONS_DIR=/app/migrations

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq5 \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY migrations ./migrations
COPY src ./src

RUN pip install --upgrade pip && pip install .

EXPOSE 8000

CMD ["law-usa", "serve", "--host", "0.0.0.0", "--port", "8000"]
