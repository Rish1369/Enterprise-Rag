"""Phase 4 tests: Prometheus /metrics, admin metrics summary, and built-in RAG Evaluation Harness."""

from __future__ import annotations

from tests.conftest import auth_headers, ingest_repo


def test_prometheus_metrics_and_admin_metrics_summary(client, tokens, sample_repo):
    source_id = ingest_repo(client, tokens["developer"], sample_repo.url)["source_id"]

    # Run two identical queries (1 miss + 1 hit) to populate RAG & cache metrics
    for _ in range(2):
        resp = client.post(
            "/api/v1/query",
            json={"source_id": source_id, "question": "where is format_name defined"},
            headers=auth_headers(tokens["viewer"]),
        )
        assert resp.status_code == 200

    # Prometheus /metrics endpoint
    metrics_resp = client.get("/metrics")
    assert metrics_resp.status_code == 200
    assert "text/plain" in metrics_resp.headers["content-type"]
    body = metrics_resp.text
    for metric_name in (
        "codesense_http_requests_total",
        "codesense_http_request_duration_seconds_bucket",
        "codesense_rag_queries_total",
        "codesense_rag_cache_hits_total",
        "codesense_rag_cache_misses_total",
        "codesense_rag_cache_hit_ratio",
        "codesense_llm_tokens_total",
        "codesense_llm_circuit_breaker_state",
        "codesense_guardrail_events_total",
    ):
        assert metric_name in body, f"Missing Prometheus metric: {metric_name}"

    # Admin metrics-summary enforces RBAC
    assert client.get("/api/v1/admin/metrics-summary", headers=auth_headers(tokens["viewer"])).status_code == 403
    assert client.get("/api/v1/admin/metrics-summary", headers=auth_headers(tokens["developer"])).status_code == 403

    summary_resp = client.get("/api/v1/admin/metrics-summary", headers=auth_headers(tokens["admin"]))
    assert summary_resp.status_code == 200
    summary = summary_resp.json()
    assert summary["tenant_query_summary"]["total_queries"] >= 2
    assert summary["tenant_query_summary"]["cache_hit_ratio"] > 0.0
    assert "circuit_breakers" in summary["live_metrics"]


def test_rag_evaluation_harness_custom_and_auto_dataset_with_tenant_isolation(
    client, tokens, sample_repo
):
    source_id = ingest_repo(client, tokens["developer"], sample_repo.url)["source_id"]

    # Viewer cannot launch eval runs (403)
    assert (
        client.post(
            "/api/v1/eval/run",
            json={"source_id": source_id},
            headers=auth_headers(tokens["viewer"]),
        ).status_code
        == 403
    )

    # 1. Custom golden dataset evaluation
    custom_resp = client.post(
        "/api/v1/eval/run",
        json={
            "source_id": source_id,
            "dataset_name": "golden_v1",
            "top_k": 5,
            "cases": [
                {
                    "question": "where is format_name defined",
                    "expected_files": ["pkg/utils.py"],
                    "expected_symbols": ["format_name"],
                },
                {
                    "question": "what calls format_name",
                    "expected_files": ["pkg/utils.py", "pkg/models.py"],
                    "expected_symbols": ["format_name"],
                },
                {
                    "question": "what does the README say about setup",
                    "expected_files": ["README.md"],
                    "expected_keywords": ["setup"],
                },
            ],
        },
        headers=auth_headers(tokens["developer"]),
    )
    assert custom_resp.status_code == 200, custom_resp.text
    report = custom_resp.json()
    assert report["eval_id"].startswith("evl_")
    assert report["dataset_name"] == "golden_v1"
    s = report["summary"]
    assert s["total_cases"] == 3
    assert 0.0 < s["context_recall_at_k"] <= 1.0
    assert 0.0 < s["mrr"] <= 1.0
    assert 0.0 <= s["citation_accuracy"] <= 1.0
    assert 0.0 < s["faithfulness_score"] <= 1.0
    assert s["avg_latency_ms"] >= 0.0

    # 2. Auto-generated dataset evaluation (no cases supplied)
    auto_resp = client.post(
        "/api/v1/eval/run",
        json={"source_id": source_id},
        headers=auth_headers(tokens["admin"]),
    )
    assert auto_resp.status_code == 200, auto_resp.text
    auto_report = auto_resp.json()
    assert auto_report["dataset_name"] == "auto_generated"
    assert auto_report["summary"]["total_cases"] >= 2

    # 3. List and fetch saved reports within tenant
    list_resp = client.get("/api/v1/eval/reports", headers=auth_headers(tokens["viewer"]))
    assert list_resp.status_code == 200
    assert list_resp.json()["total"] >= 2

    get_resp = client.get(
        f"/api/v1/eval/reports/{report['eval_id']}",
        headers=auth_headers(tokens["viewer"]),
    )
    assert get_resp.status_code == 200
    assert get_resp.json()["eval_id"] == report["eval_id"]

    # 4. Cross-tenant isolation: another tenant cannot view this eval report (404)
    reg_other = client.post(
        "/api/v1/auth/register",
        json={
            "email": "eval@other.io",
            "password": "password123",
            "full_name": "Other Eval User",
            "tenant_slug": "other-eval",
            "tenant_name": "Other Eval",
        },
    ).json()
    other_token = reg_other["access_token"]
    assert (
        client.get(
            f"/api/v1/eval/reports/{report['eval_id']}",
            headers=auth_headers(other_token),
        ).status_code
        == 404
    )
