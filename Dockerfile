# syntax=docker/dockerfile:1.7

ARG PYTHON_VERSION=3.11

# =========================================================
# Builder
# =========================================================
FROM python:${PYTHON_VERSION}-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.8.13 /uv /bin/uv

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_SYSTEM_PYTHON=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

# ---------------------------------------------------------
# Install deps FIRST
# ---------------------------------------------------------
COPY requirements.txt .

# Add CPU-only PyTorch (since FlagEmbedding needs torch) and compile lock file
RUN echo "--extra-index-url https://download.pytorch.org/whl/cpu" > requirements-cpu.txt && \
    cat requirements.txt >> requirements-cpu.txt && \
    uv pip compile requirements-cpu.txt -o requirements.lock --prerelease=allow --index-strategy unsafe-best-match

RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install -r requirements.lock \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    --prerelease=allow --index-strategy unsafe-best-match \
    --system

# ---------------------------------------------------------
# Copy source AFTER deps
# ---------------------------------------------------------
COPY app ./app

# =========================================================
# Runtime
# =========================================================
FROM python:${PYTHON_VERSION}-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    HF_HOME=/app/.cache/huggingface

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libpq5 \
    procps \
    && rm -rf /var/lib/apt/lists/*

RUN addgroup --system --gid 1000 appgroup \
    && adduser --system --uid 1000 \
       --ingroup appgroup \
       --home /home/appuser \
       appuser \
    && mkdir -p /app/logs /app/.cache/huggingface \
    && chown -R appuser:appgroup /app

COPY --from=builder /usr/local /usr/local
COPY --from=builder --chown=appuser:appgroup /app/app ./app

USER appuser

EXPOSE 8001

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -f http://127.0.0.1:8001/ || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8001"]
