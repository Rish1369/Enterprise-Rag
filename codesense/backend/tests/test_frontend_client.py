"""Phase 5 tests: Streamlit console API client, SSE parser, error mapping, graph figure builder, helpers."""

from __future__ import annotations

import sys
from pathlib import Path

import httpx
import pytest

FRONTEND_DIR = Path(__file__).resolve().parents[2] / "frontend"
if str(FRONTEND_DIR) not in sys.path:
    sys.path.insert(0, str(FRONTEND_DIR))

from api_client import (  # noqa: E402
    APIError,
    CodeSenseAPIClient,
    StreamResult,
    iter_sse_events,
    parse_eval_cases,
)
from styles import telemetry_badges  # noqa: E402
from tests.conftest import FakeLLM, ingest_repo  # noqa: E402
from views.graph_explorer import (  # noqa: E402
    build_plotly_graph_figure,
    selected_node_id,
    trace_results_frame,
)
from views.sources_hub import stage_label, summarize_job_stats  # noqa: E402


def _api(client, token=None) -> CodeSenseAPIClient:
    """Frontend client wired to the in-process FastAPI app (TestClient is an httpx.Client)."""
    return CodeSenseAPIClient(base_url="http://testserver", token=token, http=client)


def _mock_api(handler) -> CodeSenseAPIClient:
    return CodeSenseAPIClient(base_url="http://mock", token="t", http=httpx.Client(transport=httpx.MockTransport(handler)))


# --------------------------------------------------------------------------- SSE parser
def test_sse_parser_handles_chunks_crlf_comments_multiline_and_trailing_event():
    raw = [
        b": keep-alive comment\r\n",
        b"event: intent\r\n",
        b'data: {"intent": "code_lookup", "confidence": 0.9}\r\n',
        b"\r\n",
        "event: token\n",
        'data: {"token": "Hel"}\n',
        "\n",
        "event: token\ndata: {\"token\": \"lo\"}\n\n",  # whole chunk in one item
        "event: note\n",
        "data: line one\n",
        "data: line two\n",
        "\n",
        "event: done\n",
        'data: {"status": "success"}',  # no trailing blank line
    ]
    events = list(iter_sse_events(raw))
    assert [e.event for e in events] == ["intent", "token", "token", "note", "done"]
    assert events[0].data == {"intent": "code_lookup", "confidence": 0.9}
    assert events[3].data == "line one\nline two"  # non-JSON multi-line payload kept as text

    result = StreamResult()
    for e in events:
        result.apply(e)
    assert result.answer == "Hello"
    assert result.intent["intent"] == "code_lookup"
    assert result.done["status"] == "success"
    msg = result.as_message()
    assert msg["role"] == "assistant" and msg["content"] == "Hello" and msg["telemetry"]["status"] == "success"


def test_sse_parser_empty_input_yields_nothing():
    assert list(iter_sse_events([])) == []
    assert list(iter_sse_events(["", "\n", ": ping"])) == []


# --------------------------------------------------------------------------- live backend via TestClient
def test_client_login_ingest_and_stream_query_against_real_backend(client, tokens, sample_repo):
    source_id = ingest_repo(client, tokens["developer"], sample_repo.url)["source_id"]
    container = client.app.state.container
    container.plugins.register(
        "llm_provider", "basic", FakeLLM("format_name lives in [pkg/utils.py:1-3]."), set_active=True
    )

    api = _api(client)
    login = api.login("viewer@codesense.dev", "viewer123")
    assert login["user"]["role"] == "viewer"
    assert api.token and api.tenant_id == login["tenant"]["id"]

    sources = api.list_sources()["sources"]
    assert any(s["id"] == source_id for s in sources)

    seen = []
    result = StreamResult()
    for evt in api.stream_query(source_id, "what calls format_name", top_k=5):
        seen.append(evt.event)
        result.apply(evt)

    assert seen[:4] == ["intent", "plan", "retrieval", "cache"]
    assert "token" in seen
    assert seen[-2:] == ["citations", "done"]
    assert result.answer.strip()
    assert result.done["status"] == "success"
    assert result.done["provider"] == "fake_llm"
    assert result.citations["citations"], "expected grounded citations"
    session_id = result.done["session_id"]
    assert session_id

    # Follow-up in the same STM session, then read it back through the client
    follow = api.run_stream(source_id, "and where is it defined?", session_id=session_id)
    assert follow.done["session_id"] == session_id
    detail = api.get_session(session_id)
    assert [m["role"] for m in detail["messages"]][:2] == ["user", "assistant"]

    # Graph endpoints through the client feed the Plotly builder without errors
    graph = api.get_graph(source_id, limit=100)
    fig = build_plotly_graph_figure(graph["nodes"], graph["edges"])
    assert len(fig.data) >= 1
    callers = api.graph_callers(source_id, "format_name")
    assert callers["targets"]


def test_client_maps_rbac_auth_and_not_found_errors(client, tokens):
    viewer = _api(client, tokens["viewer"])
    with pytest.raises(APIError) as forbidden:
        viewer.ingest_repo("https://github.com/owner/repo")
    assert forbidden.value.status_code == 403 and forbidden.value.kind == "forbidden"

    with pytest.raises(APIError) as admin_only:
        viewer.metrics_summary()
    assert admin_only.value.kind == "forbidden"

    with pytest.raises(APIError) as bad_login:
        _api(client).login("admin@codesense.dev", "wrong-password")
    assert bad_login.value.kind == "auth"

    with pytest.raises(APIError) as no_token:
        _api(client).list_sources()
    assert no_token.value.kind == "auth"

    with pytest.raises(APIError) as missing:
        _api(client, tokens["admin"]).get_source("src_does_not_exist")
    assert missing.value.kind == "not_found"

    # Stream errors surface as APIError before any event is yielded
    with pytest.raises(APIError) as stream_missing:
        list(viewer.stream_query("src_does_not_exist", "hello"))
    assert stream_missing.value.kind == "not_found"


def test_client_rate_limit_conflict_and_unreachable_backend():
    def limited(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"detail": "Rate limit exceeded. Please retry later."}, headers={"Retry-After": "17"})

    with pytest.raises(APIError) as rl:
        _mock_api(limited).list_sources()
    assert rl.value.kind == "rate_limited" and rl.value.retry_after == 17
    assert "17s" in rl.value.message

    def conflict(request: httpx.Request) -> httpx.Response:
        return httpx.Response(409, json={"detail": {"message": "Job already active", "active_job_id": "job_1"}})

    with pytest.raises(APIError) as cf:
        _mock_api(conflict).ingest_repo("https://github.com/o/r")
    assert cf.value.kind == "conflict" and cf.value.message == "Job already active"
    assert cf.value.detail["active_job_id"] == "job_1"

    def validation(request: httpx.Request) -> httpx.Response:
        return httpx.Response(422, json={"detail": [{"loc": ["body", "repo_url"], "msg": "field required"}]})

    with pytest.raises(APIError) as val:
        _mock_api(validation).ingest_repo("x")
    assert val.value.kind == "validation" and "repo_url: field required" in val.value.message

    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    with pytest.raises(APIError) as unreachable:
        _mock_api(down).health()
    assert unreachable.value.kind == "unavailable"

    with pytest.raises(APIError) as stream_down:
        list(_mock_api(down).stream_query("src_1", "hi"))
    assert stream_down.value.kind == "unavailable"


def test_client_sends_auth_tenant_and_correlation_headers_and_drops_empty_params():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["headers"] = request.headers
        captured["url"] = str(request.url)
        return httpx.Response(200, json={"source_id": "s", "nodes": [], "edges": [], "truncated": False,
                                         "total_nodes": 0, "total_edges": 0})

    api = _mock_api(handler)
    api.tenant_id = "ten_x"
    api.get_graph("src_1", limit=50, node_types=["Class", "Function"])
    assert captured["headers"]["Authorization"] == "Bearer t"
    assert captured["headers"]["X-Tenant-ID"] == "ten_x"
    assert captured["headers"]["X-Correlation-ID"] == api.last_correlation_id
    assert "node_types=Class" in captured["url"] and "node_types=Function" in captured["url"]

    api.list_jobs(limit=10, source_id=None)
    assert "source_id" not in captured["url"]


# --------------------------------------------------------------------------- graph figure builder
_NODES = [
    {"id": "src", "type": "Source", "name": "repo"},
    {"id": "file:a.py", "type": "File", "name": "a.py", "file_path": "a.py"},
    {"id": "func:a.py::f", "type": "Function", "name": "f", "file_path": "a.py", "start_line": 1, "end_line": 3,
     "properties": {"qualname": "f"}},
    {"id": "func:a.py::g", "type": "Function", "name": "g", "file_path": "a.py", "start_line": 5, "end_line": 9},
    {"id": "cls:a.py::C", "type": "Class", "name": "C", "file_path": "a.py"},
]
_EDGES = [
    {"source": "src", "target": "file:a.py", "type": "CONTAINS"},
    {"source": "file:a.py", "target": "func:a.py::f", "type": "CONTAINS"},
    {"source": "file:a.py", "target": "func:a.py::g", "type": "CONTAINS"},
    {"source": "func:a.py::g", "target": "func:a.py::f", "type": "CALLS"},
    {"source": "func:a.py::g", "target": "missing-node", "type": "CALLS"},  # dangling edge must be ignored
]


def test_graph_figure_empty_graph_renders_placeholder():
    fig = build_plotly_graph_figure([], [])
    assert len(fig.data) == 0
    assert fig.layout.annotations[0].text == "No graph nodes to display"


def test_graph_figure_populated_has_typed_node_and_edge_traces_with_ids():
    fig = build_plotly_graph_figure(_NODES, _EDGES, highlight_ids=["func:a.py::f"], center_id="func:a.py::g")
    names = [t.name for t in fig.data]
    assert "CONTAINS (3)" in names and "CALLS (1)" in names  # dangling CALLS edge dropped
    node_traces = [t for t in fig.data if t.customdata is not None]
    all_ids = {cid for t in node_traces for cid in t.customdata}
    assert all_ids == {n["id"] for n in _NODES}
    func_trace = next(t for t in node_traces if t.name.startswith("Function"))
    assert "star" in list(func_trace.marker.symbol)
    assert any("qualname: f" in h for h in func_trace.hovertext)


def test_graph_figure_node_type_filter_drops_nodes_and_their_edges():
    fig = build_plotly_graph_figure(_NODES, _EDGES, node_types=["Function"])
    node_traces = [t for t in fig.data if t.customdata is not None]
    assert [t.name for t in node_traces] == ["Function (2)"]
    edge_names = [t.name for t in fig.data if t.customdata is None]
    assert edge_names == ["CALLS (1)"]

    only_missing = build_plotly_graph_figure(_NODES, _EDGES, node_types=["DocSection"])
    assert len(only_missing.data) == 0  # filtered to nothing -> placeholder, no crash

    single = build_plotly_graph_figure(_NODES[:1], [])
    assert len(single.data) == 1


def test_selected_node_id_and_trace_frame_helpers():
    assert selected_node_id({"selection": {"points": [{"customdata": "func:a.py::f"}]}}) == "func:a.py::f"
    assert selected_node_id({"selection": {"points": [{"customdata": ["cls:a.py::C"]}]}}) == "cls:a.py::C"
    assert selected_node_id({"selection": {"points": []}}) is None
    assert selected_node_id(None) is None

    df = trace_results_frame([{"id": "func:x", "name": "x", "type": "Function", "depth": 1, "lines": [4, 9]}])
    assert df.iloc[0]["Lines"] == "4, 9"


# --------------------------------------------------------------------------- misc helpers
def test_parse_eval_cases_validation():
    cases = parse_eval_cases('{"cases": [{"question": " q1 ", "expected_files": ["a.py"]}]}')
    assert cases == [{"question": "q1", "expected_files": ["a.py"], "expected_keywords": [], "expected_symbols": []}]
    for bad in ("not json", "[]", '[{"expected_files": []}]', '{"cases": 3}'):
        with pytest.raises(ValueError):
            parse_eval_cases(bad)


def test_telemetry_badges_and_job_helpers():
    html = telemetry_badges(
        {"blocked": True, "cache_hit": True, "grounding_score": 0.82, "citation_accuracy": 1.0,
         "redaction_count": 2, "latency_ms": 120, "provider": "<script>", "estimated_cost_usd": 0.00012}
    )
    assert "BLOCKED" in html and "CACHE HIT" in html and "REDACTED (2)" in html
    assert "Grounding 0.82" in html and "$0.0001" in html
    assert "<script>" not in html and "&lt;script&gt;" in html
    assert telemetry_badges({}) == ""

    assert stage_label("PARSING") == "3/6 · Parsing"
    assert stage_label("FAILED") == "Failed"
    lines = summarize_job_stats(
        {"files": {"added": 3, "changed": 0}, "chunks_indexed": 12, "chunks_total": 12,
         "graph": {"nodes": 9, "edges": 14}, "semantic_cache_invalidated": 1}
    )
    assert any("Graph: 9 nodes" in line for line in lines)
    assert summarize_job_stats({}) == []
