# ==============================================================================
# CodeSense Enterprise (v3.0) — Multi-Stage Dockerfile (backend + frontend)
#
# Build targets:
#   docker build --target backend  -t codesense-backend:3.0  .
#   docker build --target frontend -t codesense-frontend:3.0 .
# ==============================================================================

FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# ------------------------------------------------------------------------------
# Stage 1: FastAPI Backend (PostgreSQL + pgvector, FastEmbed, NetworkX, Git)
# ------------------------------------------------------------------------------
FROM base AS backend

WORKDIR /app

# git is required for GitHubRepoAdapter; curl is used by Docker HEALTHCHECK
RUN apt-get update \
    && apt-get install -y --no-install-recommends git curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Create non-root runtime user
RUN useradd --create-home --shell /bin/bash --uid 10001 codesense

COPY codesense/backend/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY codesense/backend/app /app/app
COPY codesense/backend/parser /app/parser
COPY codesense/backend/.env.example /app/.env.example

RUN mkdir -p /app/storage && chown -R codesense:codesense /app

USER codesense

EXPOSE 8000

HEALTHCHECK --interval=20s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

# ------------------------------------------------------------------------------
# Stage 2: Streamlit Enterprise Console Frontend
# ------------------------------------------------------------------------------
FROM base AS frontend

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --shell /bin/bash --uid 10001 codesense

COPY codesense/frontend/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY codesense/frontend /app

RUN chown -R codesense:codesense /app

USER codesense

EXPOSE 8501

ENV API_URL=http://backend:8000

HEALTHCHECK --interval=20s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8501/_stcore/health || exit 1

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
