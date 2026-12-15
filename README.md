# CodeSense Enterprise (v3.0)

**Multi-Tenant Agentic GraphRAG Platform** — Enterprise-grade codebase & document intelligence built with **FastAPI**, **PostgreSQL 16 + `pgvector`**, **Knowledge Graphs (NetworkX)**, **Hybrid Retrieval (pgvector + Code-Aware BM25 + RRF + FlashRank)**, **Two-Tier Memory (STM + LTM)**, **Guardrails**, **Resilient Multi-Provider LLM Gateway**, **Prometheus Observability**, **Built-In RAG Evaluation Harness**, and a **Modular Streamlit Enterprise Console**.

> **Zero-Friction & Reproducible:** Runs locally out-of-the-box with zero paid API keys (offline synthesizer + automatic SQLite mirror fallback when local Postgres isn't running) **or** in full production-like **PostgreSQL 16 + `pgvector`** mode via a single `docker compose up --build` command.

---

## Evolution: Naive RAG → CodeSense v2.0 → CodeSense Enterprise v3.0

| Capability | Naive RAG | CodeSense v2.0 | **CodeSense Enterprise v3.0** |
|---|---|---|---|
| **Storage & Vector DB** | Local flat files | Local FAISS + JSON registry | **Unified PostgreSQL 16 + `pgvector` HNSW** (direct `psycopg` v3, ACID FK cascades, SQLite mirror fallback) |
| **Security & Tenancy** | Single user, wildcard CORS | Single user, wildcard CORS | **Multi-Tenant Isolation + JWT Auth + RBAC (`admin`, `developer`, `viewer`) + Audit Logs + Sliding-Window Rate Limiter** |
| **Ingestion** | Sync repo clone | Sync GitHub clone | **Async `202 Accepted` Job Pipeline** (GitHub Repos + PDF/MD/TXT Uploads, SHA-256 incremental diff, retry, cascading delete) |
| **Retrieval & Graph** | Dense top-k | Dense + BM25 + FlashRank | **3-Stage Agentic Orchestrator** (`IntentClassifier` → `RetrievalPlanner` → `VectorSubAgent` + `GraphSubAgent` over AST `CALLS`/`IMPORTS`/`INHERITS`) |
| **Memory & Caching** | None | In-memory dict | **Persistent STM (sliding window + rolling compaction) + LTM preference extraction + `pgvector` Semantic Cache (cosine ≥ 0.92)** |
| **LLM Resilience** | Single API key | Basic multi-provider | **Resilient Gateway** (Ordered fallback chain, per-provider `CLOSED/OPEN/HALF_OPEN` circuit breakers, exponential backoff, USD cost tracking) |
| **Guardrails** | None | None | **Prompt Injection Detector + PII/Secret Redactor + `[file:start-end]` Citation Verifier (`grounding_score`)** |
| **Observability & Eval** | `print()` logs | Basic trace | **Structured JSON Logs (`X-Correlation-ID`) + Prometheus `/metrics` + Built-In RAG Eval Harness (Recall@K, MRR, Faithfulness)** |
| **Frontend** | Basic chat | Single-file Streamlit | **Modular 4-Tab Enterprise Console** (Auth/Workspace switcher, Async Sources Hub, Live SSE Chat, Plotly Graph Explorer, Observability & Eval Dashboard) |

---

## Architecture Overview

See [codesense/backend/ARCHITECTURE.md](codesense/backend/ARCHITECTURE.md) for full Mermaid system/sequence/ER diagrams, Architectural Decision Records (ADRs), Capstone-vs-Production trade-offs, and the Viva Defense Q&A guide.

```text
codesense/
├── backend/
│   ├── app/
│   │   ├── main.py                  # FastAPI app factory, lifespan, middleware
│   │   ├── config.py                # Pydantic v2 BaseSettings (.env driven)
│   │   ├── container.py             # Dependency Injection container
│   │   ├── api/
│   │   │   ├── middleware/          # correlation_id, auth, rbac, tenant_context, rate_limit
│   │   │   ├── routes/              # auth, tenants, ingest, sources, graph, query, sessions, eval, admin, health (/metrics)
│   │   │   └── schemas/             # Pydantic v2 request/response DTOs
│   │   ├── db/                      # Direct psycopg3 + pgvector pool, HNSW DDL, migrations, tenant-scoped repos
│   │   ├── plugins/                 # ABC interfaces, PluginRegistry, pgvector, BM25, NetworkX, GitHub/Upload adapters, ResilientLLMGateway
│   │   ├── services/                # ingestion, retrieval, rag_agent, context, memory (STM/LTM), guardrails, evaluation
│   │   └── monitoring/              # Structured JSON logger + Prometheus MetricsRegistry
│   ├── tests/                       # 98 automated unit & E2E integration tests
│   └── ARCHITECTURE.md              # Diagrams, ADRs, benchmarks & viva guide
└── frontend/
    ├── app.py                       # Streamlit Enterprise Console entrypoint
    ├── api_client.py                # Typed HTTP + SSE client
    ├── styles.py                    # Dark glassmorphic theme & badges
    └── views/                       # auth_view, sources_hub, chat_workspace, graph_explorer, observability_eval
```

---

## Quick Start

### Option A — One-Command Docker Mode (PostgreSQL 16 + `pgvector`, Recommended)

Prerequisites: Docker Desktop / Docker Engine with Compose v2.

```bash
cp .env.example .env
# Optional: add GROQ_API_KEY, OPENAI_API_KEY, or ANTHROPIC_API_KEY in .env
docker compose up --build
```

- **Streamlit Enterprise Console:** http://localhost:8501
- **FastAPI Interactive Docs (Swagger):** http://localhost:8000/docs
- **Health & Readiness:** http://localhost:8000/health
- **Prometheus Metrics:** http://localhost:8000/metrics

### Option B — Zero-Friction Local Dev Mode (No Docker / No API Keys Needed)

Prerequisites: Python 3.10–3.12 and `git`.

```bash
# 1. Install dependencies
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r codesense/backend/requirements.txt

# 2. Optional env setup (runs offline out-of-the-box with automatic SQLite mirror fallback)
cp codesense/backend/.env.example codesense/backend/.env

# 3. Start Backend API (Terminal 1)
cd codesense/backend
uvicorn app.main:app --reload --port 8000

# 4. Start Streamlit Enterprise Console (Terminal 2)
streamlit run codesense/frontend/app.py
```

---

## Demo Workspace Credentials

When `SEED_DEMO_DATA=true` (enabled by default), the `default` workspace is auto-seeded on startup (also available via 1-click buttons on the login page):

| Role | Email | Password | Permissions |
|---|---|---|---|
| **Admin** | `admin@codesense.dev` | `admin123` | Tenants, users, ingest, delete sources, query, graph, eval, audit logs, metrics |
| **Developer** | `dev@codesense.dev` | `dev12345` | Ingest repos/docs, retry jobs, query, graph, sessions/memory, run eval benchmarks |
| **Viewer** | `viewer@codesense.dev` | `viewer123` | Read sources, query/SSE stream, graph explorer, own sessions/memory, view eval reports |

---

## API Reference (`/api/v1`)

| Group | Endpoints |
|---|---|
| **Health & Telemetry** | `GET /health`, `GET /metrics` (Prometheus text) |
| **Auth & Tenants** | `POST /api/v1/auth/register`, `POST /api/v1/auth/login`, `GET /api/v1/auth/me`, `GET /api/v1/tenants/me`, `POST /api/v1/tenants`, `GET /api/v1/tenants/users`, `PATCH /api/v1/tenants/users/{id}/role` |
| **Async Ingestion & Sources** | `POST /api/v1/ingest/repo` (`202`), `POST /api/v1/ingest/upload` (`202`), `GET /api/v1/ingest/jobs`, `GET /api/v1/ingest/jobs/{id}`, `POST /api/v1/ingest/jobs/{id}/retry`, `GET /api/v1/sources`, `GET /api/v1/sources/{id}`, `GET /api/v1/sources/{id}/documents`, `DELETE /api/v1/sources/{id}` |
| **Knowledge Graph** | `GET /api/v1/graph/{source_id}`, `/search`, `/neighbors`, `/callers`, `/dependents` |
| **Agentic RAG & Memory** | `POST /api/v1/query`, `POST /api/v1/query/stream` (SSE: `intent → plan → retrieval → cache → guardrail → token* → citations → done`), `POST/GET/DELETE /api/v1/sessions`, `GET/DELETE /api/v1/memory` |
| **Admin & RAG Eval** | `GET /api/v1/admin/audit-logs`, `GET /api/v1/admin/metrics-summary`, `GET /api/v1/admin/plugins`, `POST /api/v1/eval/run`, `GET /api/v1/eval/reports`, `GET /api/v1/eval/reports/{id}` |

---

## Running Tests

All **98 unit, frontend-client, and end-to-end integration tests** run completely offline with zero external API keys:

```bash
cd codesense/backend

# Default: SQLite mirror (fully offline, no Docker needed)
pytest -q

# Full PostgreSQL 16 + pgvector test run via Docker
docker run -d --name cs-pg -e POSTGRES_USER=codesense -e POSTGRES_PASSWORD=codesense \
  -e POSTGRES_DB=codesense -p 55432:5432 pgvector/pgvector:pg16
TEST_DATABASE_URL=postgresql://codesense:codesense@localhost:55432/codesense pytest -q
```

---

## Benchmark Summary (Built-In Evaluation Harness)

Evaluated via `POST /api/v1/eval/run` across all 5 intent classes (`symbol_lookup`, `architecture_dependency`, `code_explanation`, `doc_qa`, `comparative_multi_hop`) on a multi-language Python + TypeScript + Markdown repository (`top_k=5`):

| Metric | Score |
|---|---|
| **Context Recall@5** | **1.00 (100%)** |
| **Mean Reciprocal Rank (MRR)** | **1.00** |
| **Citation Accuracy** | **1.00 (100%)** |
| **Faithfulness / Grounding Score** | **1.00** |
| **Avg Latency (Offline Mode)** | **2.63 ms** (Cold: `2.86 ms` → Warm Semantic Cache Hit: `1.13 ms`) |
