FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_HTTP_TIMEOUT=180 \
    UV_PYTHON_DOWNLOADS=never \
    UV_PYTHON_PREFERENCE=only-system \
    UV_PROJECT_ENVIRONMENT=/opt/venv

COPY --from=ghcr.io/astral-sh/uv:0.14 /uv /usr/local/bin/uv

WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project --no-cache

COPY README.md ./
COPY shared/ shared/
COPY collector/ collector/
RUN mkdir -p training && touch training/__init__.py
RUN uv sync --frozen --no-dev --no-editable --no-cache

FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    HF_HOME=/app/data/hf_cache

RUN groupadd --gid 1000 d2oracle && useradd --uid 1000 --gid 1000 --no-create-home --shell /usr/sbin/nologin d2oracle
WORKDIR /app

COPY --from=builder /opt/venv /opt/venv

RUN mkdir -p /app/data/hf_cache && chown -R d2oracle:d2oracle /app

USER d2oracle

HEALTHCHECK --interval=60s --timeout=10s --start-period=30s --retries=3 \
    CMD python -c "import os, sqlite3, sys; p = os.environ.get('SQLITE_PATH', '/app/data/d2oracle.sqlite3'); sys.exit(1) if not os.path.exists(p) else None; c = sqlite3.connect(f'file:{p}?mode=ro', uri=True, timeout=5); c.execute('SELECT 1').fetchone(); c.close()"

ENTRYPOINT ["d2oracle-collector"]
