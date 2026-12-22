FROM python:3.12-slim

WORKDIR /app

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

COPY pyproject.toml ./
RUN uv sync --no-dev

COPY app ./app
RUN mkdir -p /app/data /app/semantic

ENV BACKEND_PORT=8100 \
    SEMANTIC_DIR=/app/semantic \
    SESSION_DB_PATH=/app/data/sessions.db

EXPOSE 8100

CMD ["sh", "-c", "uv run uvicorn app.main:app --host 0.0.0.0 --port ${BACKEND_PORT:-8100}"]
