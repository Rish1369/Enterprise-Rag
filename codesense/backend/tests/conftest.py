"""Pytest configuration and shared fixtures for CodeSense Enterprise v3.0."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict

import pytest
from fastapi.testclient import TestClient

# Ensure `codesense/backend` is importable regardless of working directory
BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import Settings
from app.main import create_app


# Set TEST_DATABASE_URL=postgresql://... to run the whole suite against real PostgreSQL + pgvector
# (each test gets a freshly reset `public` schema). Default: in-memory SQLite mirror.
TEST_DATABASE_URL = os.environ.get("TEST_DATABASE_URL", "sqlite:///:memory:")


def _reset_postgres_schema(url: str) -> None:
    import psycopg

    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute("DROP SCHEMA IF EXISTS public CASCADE")
        conn.execute("CREATE SCHEMA public")


@pytest.fixture()
def test_settings(tmp_path: Path) -> Settings:
    if TEST_DATABASE_URL.startswith("postgres"):
        _reset_postgres_schema(TEST_DATABASE_URL)
    return Settings(
        environment="testing",
        database_url=TEST_DATABASE_URL,
        auto_sqlite_fallback=not TEST_DATABASE_URL.startswith("postgres"),
        vector_backend="pgvector",
        graph_backend="networkx",
        jwt_secret_key="test-super-secret-jwt-key-minimum-32-bytes-long",
        jwt_access_token_expire_minutes=30,
        seed_demo_data=True,
        rate_limit_enabled=True,
        rate_limit_requests=100,
        rate_limit_window_seconds=60,
        storage_root=str(tmp_path / "storage"),
        log_level="WARNING",
        # Phase 2: offline deterministic embeddings, synchronous jobs, local git fixtures
        embedding_provider="hash",
        ingestion_executor="inline",
        allow_local_repo_paths=True,
        # Phase 3: avoid downloading FlashRank weights in unit tests
        reranker_enabled=False,
        # Isolate offline unit tests from any developer API keys stored in local .env
        gemini_api_key="",
        groq_api_key="",
        openai_api_key="",
        anthropic_api_key="",
        huggingfacehub_api_token="",
    )


@pytest.fixture()
def client(test_settings: Settings):
    app = create_app(settings=test_settings)
    with TestClient(app) as tc:
        yield tc


def auth_headers(token: str, tenant_id: str | None = None) -> Dict[str, str]:
    headers = {"Authorization": f"Bearer {token}"}
    if tenant_id:
        headers["X-Tenant-ID"] = tenant_id
    return headers


def login_as(client: TestClient, email: str, password: str) -> Dict:
    resp = client.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert resp.status_code == 200, resp.text
    return resp.json()


# --------------------------------------------------------------------------- Phase 2 fixtures
DEMO_CREDENTIALS = {
    "admin": ("admin@codesense.dev", "admin123"),
    "developer": ("dev@codesense.dev", "dev12345"),
    "viewer": ("viewer@codesense.dev", "viewer123"),
}

SAMPLE_REPO_FILES: Dict[str, str] = {
    "pkg/__init__.py": "",
    "pkg/utils.py": (
        "def format_name(n):\n"
        "    \"\"\"Title-case a user name.\"\"\"\n"
        "    return n.title()\n"
        "\n"
        "\n"
        "def helper():\n"
        "    return format_name('x')\n"
    ),
    "pkg/models.py": (
        "from pkg.utils import format_name\n"
        "\n"
        "\n"
        "class BaseModel:\n"
        "    def save(self):\n"
        "        return True\n"
        "\n"
        "\n"
        "class User(BaseModel):\n"
        "    def greet(self):\n"
        "        self.save()\n"
        "        return format_name(self.name)\n"
    ),
    "pkg/service.py": (
        "from .models import User\n"
        "import pkg.utils as u\n"
        "import numpy as np\n"
        "\n"
        "\n"
        "def create_user():\n"
        "    user = User()\n"
        "    u.helper()\n"
        "    return user.greet()\n"
    ),
    "web/base.ts": "export class BaseClient {\n  request(path: string) {\n    return path;\n  }\n}\n",
    "web/util.ts": "export function formatDate(d: Date): string {\n  return d.toISOString();\n}\n",
    "web/api.ts": (
        "import { formatDate } from './util';\n"
        "import { BaseClient } from './base';\n"
        "\n"
        "export class ApiClient extends BaseClient {\n"
        "  fetchUser(id: string) {\n"
        "    this.request('/users/' + id);\n"
        "    return formatDate(new Date());\n"
        "  }\n"
        "}\n"
    ),
    "README.md": "# Demo Repo\nA tiny sample project.\n\n## Setup\nRun `pip install -r requirements.txt`.\n\n## Usage\nCall `create_user()`.\n",
    "node_modules/leftpad/index.js": "module.exports = function leftpad() {}\n",
}


class GitRepoFixture:
    """A real local git repository used as an offline stand-in for GitHub."""

    def __init__(self, path: Path):
        from git import Actor, Repo

        self.path = path
        self._actor = Actor("CodeSense Tests", "tests@codesense.invalid")
        path.mkdir(parents=True, exist_ok=True)
        self.repo = Repo.init(path)

    def write(self, files: Dict[str, str | bytes]) -> None:
        for rel, content in files.items():
            target = self.path / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(content, bytes):
                target.write_bytes(content)
            else:
                target.write_text(content, encoding="utf-8", newline="\n")
        self.repo.index.add([rel for rel in files])

    def delete(self, rel: str) -> None:
        self.repo.index.remove([rel], working_tree=True)

    def commit(self, message: str = "update") -> str:
        return self.repo.index.commit(message, author=self._actor, committer=self._actor).hexsha

    @property
    def url(self) -> str:
        return self.path.as_posix()


@pytest.fixture()
def sample_repo(tmp_path: Path) -> GitRepoFixture:
    repo = GitRepoFixture(tmp_path / "origin_repo")
    repo.write(SAMPLE_REPO_FILES)
    repo.write({"assets/logo.png": b"\x89PNG\r\n\x1a\n\x00\x00binary", "data/blob.dat": b"abc\x00\x01\x02"})
    repo.commit("initial")
    return repo


@pytest.fixture()
def tokens(client) -> Dict[str, str]:
    return {role: login_as(client, email, pw)["access_token"] for role, (email, pw) in DEMO_CREDENTIALS.items()}


def seed_semantic_cache(container, tenant_id: str, source_id: str, entry_id: str) -> None:
    """Insert a semantic_cache row valid on both PostgreSQL (vector(dim)) and the SQLite mirror."""
    dim = container.settings.embedding_dim
    vector = "[" + ",".join(["0.1"] * dim) + "]"
    with container.db.transaction() as conn:
        conn.execute(
            """
            INSERT INTO semantic_cache (id, tenant_id, source_id, query_text, query_embedding,
                                        response_payload, hit_count, created_at)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (entry_id, tenant_id, source_id, "cached question", vector, "{}", 0, "2026-01-01T00:00:00+00:00"),
        )


def ingest_repo(client, token: str, repo_url: str, **extra) -> Dict:
    resp = client.post("/api/v1/ingest/repo", json={"repo_url": repo_url, **extra}, headers=auth_headers(token))
    assert resp.status_code == 202, resp.text
    return resp.json()


def get_job(client, token: str, job_id: str) -> Dict:
    resp = client.get(f"/api/v1/ingest/jobs/{job_id}", headers=auth_headers(token))
    assert resp.status_code == 200, resp.text
    return resp.json()


def make_pdf(pages: list) -> bytes:
    """Build a minimal valid multi-page PDF with real text layers (no third-party writer needed)."""
    objects = []
    font_id = 3 + 2 * len(pages)
    kids = " ".join(f"{3 + 2 * i} 0 R" for i in range(len(pages)))
    objects.append("<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>")
    for i, text in enumerate(pages):
        safe = text.replace("\\", "\\\\").replace("(", r"\(").replace(")", r"\)")
        stream = f"BT /F1 12 Tf 72 720 Td ({safe}) Tj ET"
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> /Contents {4 + 2 * i} 0 R >>"
        )
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
    objects.append("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for num, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{num} 0 obj\n{body}\nendobj\n".encode("latin-1")
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


# --------------------------------------------------------------------------- Phase 3 helpers
class FakeLLM:
    """Deterministic ILLMProvider stand-in that records calls and returns scripted responses."""

    def __init__(self, response_text: str = "Mocked grounded answer.", provider_name: str = "fake_llm"):
        self.response_text = response_text
        self.provider_name = provider_name
        self.calls: list[dict] = []

    def get_active_provider(self) -> str:
        return self.provider_name

    def get_active_model(self) -> str:
        return "gpt-4o-mini"

    def complete(self, system_prompt: str, user_prompt: str, temperature: float = 0.1) -> str:
        self.calls.append({"mode": "complete", "system_prompt": system_prompt, "user_prompt": user_prompt})
        return self.response_text

    def stream_complete(self, system_prompt: str, user_prompt: str, temperature: float = 0.1):
        self.calls.append({"mode": "stream", "system_prompt": system_prompt, "user_prompt": user_prompt})
        words = self.response_text.split(" ")
        for idx, w in enumerate(words):
            yield w + (" " if idx < len(words) - 1 else "")

    def health_check(self) -> Dict:
        return {"status": "healthy", "provider": self.provider_name}


def parse_sse_events(raw_text: str) -> list[dict]:
    """Parse standard SSE response text into `[{"event": ..., "data": <parsed json>}, ...]`."""
    import json

    events = []
    cur_event = None
    cur_data = []
    for raw_line in raw_text.splitlines():
        line = raw_line.rstrip("\r")
        if not line:
            if cur_event is not None or cur_data:
                data_str = "\n".join(cur_data)
                try:
                    parsed = json.loads(data_str)
                except Exception:
                    parsed = data_str
                events.append({"event": cur_event or "message", "data": parsed})
                cur_event = None
                cur_data = []
            continue
        if line.startswith("event:"):
            cur_event = line[6:].strip()
        elif line.startswith("data:"):
            cur_data.append(line[5:].strip())
    if cur_event is not None or cur_data:
        data_str = "\n".join(cur_data)
        try:
            parsed = json.loads(data_str)
        except Exception:
            parsed = data_str
        events.append({"event": cur_event or "message", "data": parsed})
    return events
