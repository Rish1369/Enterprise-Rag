"""Admin observability dashboard + RAG evaluation benchmark runner and report history."""

from __future__ import annotations

import json
from typing import Any, Dict, List

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from api_client import parse_eval_cases
from styles import circuit_card, fmt_float, fmt_int, fmt_ms, fmt_pct, fmt_usd, kpi_card
from views.common import can_write, get_client, is_admin, load_sources, require_source, role_notice, safe_call

AUDIT_ACTIONS = [
    "(all)",
    "auth.login",
    "auth.login_failed",
    "auth.register",
    "guardrail.injection_blocked",
    "guardrail.injection_flagged",
    "guardrail.pii_redacted",
    "rbac.denied",
    "rate_limit.exceeded",
    "tenant.created",
    "tenant.isolation_violation",
    "ingestion.queued",
    "ingestion.completed",
    "ingestion.failed",
    "ingestion.retried",
    "source.deleted",
    "eval.completed",
]

SAMPLE_DATASET = json.dumps(
    [
        {
            "question": "Where is format_name defined and what does it do?",
            "expected_files": ["pkg/utils.py"],
            "expected_keywords": ["format_name"],
            "expected_symbols": ["format_name"],
        }
    ],
    indent=2,
)

_CHART_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color="#e5e7eb"),
    margin=dict(l=10, r=10, t=40, b=10),
    height=300,
)


def _kpi_row(items: List[tuple]) -> None:
    cols = st.columns(len(items))
    for col, (label, value, hint) in zip(cols, items):
        col.markdown(kpi_card(label, value, hint), unsafe_allow_html=True)


# ---------------------------------------------------------------------- observability
def _charts(recent: List[Dict[str, Any]], live: Dict[str, Any]) -> None:
    c1, c2, c3 = st.columns(3)
    if recent:
        df = pd.DataFrame(recent)
        df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce")
        df = df.sort_values("created_at")
        with c1:
            fig = px.line(df, x="created_at", y="latency_ms", markers=True, title="Query latency (ms)",
                          color_discrete_sequence=["#818cf8"])
            fig.update_layout(**_CHART_LAYOUT, xaxis_title=None, yaxis_title=None)
            st.plotly_chart(fig, width="stretch", key="obs_latency")
        with c2:
            counts = df.groupby(["intent", "strategy"], dropna=False).size().reset_index(name="queries")
            counts["intent"] = counts["intent"].fillna("unknown")
            counts["strategy"] = counts["strategy"].fillna("unknown")
            fig = px.bar(counts, x="intent", y="queries", color="strategy", title="Intent × strategy",
                         color_discrete_sequence=px.colors.qualitative.Pastel)
            fig.update_layout(**_CHART_LAYOUT, xaxis_title=None, yaxis_title=None)
            st.plotly_chart(fig, width="stretch", key="obs_intent")
    else:
        c1.info("No queries recorded for this workspace yet.")
    with c3:
        tokens = live.get("llm_tokens_by_provider") or {}
        if tokens:
            provs = list(tokens)
            fig = go.Figure(
                [
                    go.Bar(name="prompt", x=provs, y=[tokens[p].get("prompt", 0) for p in provs], marker_color="#6366f1"),
                    go.Bar(name="completion", x=provs, y=[tokens[p].get("completion", 0) for p in provs], marker_color="#06b6d4"),
                ]
            )
            fig.update_layout(**_CHART_LAYOUT, barmode="stack", title="LLM tokens by provider")
            st.plotly_chart(fig, width="stretch", key="obs_tokens")
        else:
            st.caption("No LLM token usage recorded yet (offline/extractive mode or no queries).")


def _observability() -> None:
    st.markdown("### 📈 Observability")
    if not is_admin():
        role_notice("Admin")
        st.caption("Live metrics, circuit breakers and audit logs are restricted to workspace admins.")
        return
    client = get_client()
    c1, c2 = st.columns([4, 1])
    window = c1.select_slider("Recent query window", [25, 50, 100, 200], value=50, key="obs_window")
    if c2.button("🔄 Refresh", width="stretch"):
        st.rerun()
    data = safe_call(client.metrics_summary, window, context="Metrics summary")
    if data is None:
        return
    live = data.get("live_metrics") or {}
    tq = data.get("tenant_query_summary") or {}

    _kpi_row(
        [
            ("Total queries", fmt_int(tq.get("total_queries")), f"last {window}"),
            ("Avg latency", fmt_ms(tq.get("avg_latency_ms")), "tenant"),
            ("Cache hit ratio", fmt_pct(tq.get("cache_hit_ratio")), f"live {fmt_pct(live.get('cache_hit_ratio'))}"),
            ("Avg grounding", fmt_float(tq.get("avg_grounding_score")), "0–1"),
            ("Total tokens", fmt_int((tq.get("total_prompt_tokens") or 0) + (tq.get("total_completion_tokens") or 0)),
             f"{fmt_int(tq.get('total_prompt_tokens'))} prompt"),
            ("Est. cost", fmt_usd(tq.get("total_estimated_cost_usd")), f"process {fmt_usd(live.get('total_estimated_cost_usd'))}"),
        ]
    )
    _charts(data.get("recent_queries") or [], live)

    left, right = st.columns([1, 1], gap="large")
    with left:
        st.markdown("#### ⚡ LLM circuit breakers")
        circuits = live.get("circuit_breakers") or {}
        if circuits:
            cols = st.columns(min(3, len(circuits)))
            for i, (prov, snap) in enumerate(circuits.items()):
                cols[i % len(cols)].markdown(circuit_card(prov, snap), unsafe_allow_html=True)
        else:
            st.caption("No resilient gateway circuit data (basic gateway active).")
        cost = live.get("llm_cost_usd_by_provider") or {}
        if cost:
            st.caption("Cost by provider: " + " · ".join(f"{p} {fmt_usd(v)}" for p, v in cost.items()))
    with right:
        st.markdown("#### 🛡️ Guardrail events")
        events = live.get("guardrail_events") or {}
        if events:
            st.dataframe(
                pd.DataFrame([{"Guardrail": k.split(":")[0], "Action": k.split(":")[-1], "Count": v} for k, v in events.items()]),
                hide_index=True,
                width="stretch",
            )
        else:
            st.caption("No guardrail events recorded since the backend started.")
        st.caption(
            f"HTTP requests: {fmt_int(live.get('http_requests_total'))} · avg {fmt_ms(live.get('avg_http_latency_ms'))} · "
            f"RAG queries: {fmt_int(live.get('rag_queries_total'))}"
        )

    st.markdown("#### 🧾 Audit log")
    c1, c2 = st.columns([3, 1])
    action = c1.selectbox("Filter by action", AUDIT_ACTIONS, key="audit_action")
    limit = c2.number_input("Limit", 10, 500, 100, step=10, key="audit_limit")
    logs = (safe_call(client.audit_logs, int(limit), None if action == "(all)" else action, context="Audit logs") or {}).get("logs", [])
    if logs:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Time": str(l.get("created_at", ""))[:19].replace("T", " "),
                        "Action": l.get("action"),
                        "Status": l.get("status"),
                        "User": l.get("user_id"),
                        "Resource": f"{l.get('resource_type') or ''}:{l.get('resource_id') or ''}".strip(":"),
                        "IP": l.get("ip_address"),
                        "Correlation": l.get("correlation_id"),
                        "Details": json.dumps(l.get("details") or {}, default=str)[:200],
                    }
                    for l in logs
                ]
            ),
            hide_index=True,
            width="stretch",
            height=320,
        )
    else:
        st.caption("No audit entries for this filter.")

    with st.expander("📜 Raw Prometheus /metrics"):
        if st.toggle("Load exposition text", key="prom_toggle"):
            text = safe_call(client.prometheus_metrics, context="Prometheus")
            if text:
                st.code(text[:20000], language="text")
            st.caption(f"Scrape URL: `{client.base_url}/metrics`")


# ---------------------------------------------------------------------- evaluation
def render_eval_report(report: Dict[str, Any]) -> None:
    s = report.get("summary") or {}
    st.markdown(
        f"**{report.get('dataset_name')}** on **{report.get('source_name')}** · "
        f"`{report.get('eval_id')}` · {str(report.get('created_at', ''))[:19].replace('T', ' ')}"
    )
    _kpi_row(
        [
            (f"Recall@{s.get('top_k', 'K')}", fmt_pct(s.get("context_recall_at_k")), f"{s.get('total_cases', 0)} cases"),
            ("MRR", fmt_float(s.get("mrr"), 3), ""),
            ("Citation acc.", fmt_pct(s.get("citation_accuracy")), ""),
            ("Faithfulness", fmt_float(s.get("faithfulness_score")), ""),
            ("Grounding", fmt_float(s.get("grounding_score")), ""),
            ("Avg latency", fmt_ms(s.get("avg_latency_ms")), ""),
        ]
    )
    cases = report.get("cases") or []
    if cases:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Question": c.get("question"),
                        "Intent": c.get("intent"),
                        "Strategy": c.get("strategy"),
                        "Recall@K": c.get("context_recall_at_k"),
                        "MRR": c.get("mrr"),
                        "Citation acc.": c.get("citation_accuracy"),
                        "Faithfulness": c.get("faithfulness_score"),
                        "Grounding": c.get("grounding_score"),
                        "Latency ms": c.get("latency_ms"),
                        "Expected files": ", ".join(c.get("expected_files") or []),
                        "Retrieved files": ", ".join(dict.fromkeys(c.get("retrieved_files") or [])),
                    }
                    for c in cases
                ]
            ),
            hide_index=True,
            width="stretch",
        )


def _evaluation(sources: List[Dict[str, Any]]) -> None:
    st.markdown("### 🧪 RAG Evaluation Benchmark")
    client = get_client()
    source = require_source(sources)

    if source is not None:
        if can_write():
            c1, c2, c3 = st.columns([2, 1, 1])
            dataset_name = c1.text_input("Dataset name (optional)", key="eval_name", placeholder="auto_generated")
            top_k = c2.slider("Top-K", 1, 20, 5, key="eval_top_k")
            c3.markdown("<div style='height:1.75rem'></div>", unsafe_allow_html=True)
            run_auto = c3.button("▶ Run RAG Benchmark", type="primary", width="stretch")

            with st.expander("Custom golden dataset (JSON)"):
                uploaded = st.file_uploader("Upload dataset .json", type=["json"], key="eval_upload")
                default_text = uploaded.getvalue().decode("utf-8", errors="replace") if uploaded else SAMPLE_DATASET
                raw = st.text_area("Cases", default_text, height=200, key=f"eval_json_{bool(uploaded)}")
                run_custom = st.button("▶ Run with custom cases", key="eval_custom_btn")

            cases = None
            if run_custom:
                try:
                    cases = parse_eval_cases(raw)
                except ValueError as exc:
                    st.error(str(exc))
                    run_custom = False
            if run_auto or run_custom:
                with st.spinner(f"Running benchmark on {source['name']}… (each case is a full RAG query)"):
                    report = safe_call(
                        client.run_eval, source["id"], dataset_name.strip() or None, top_k, cases, context="Benchmark"
                    )
                if report:
                    st.session_state["last_eval_report"] = report
                    st.success(f"Benchmark complete · {report['summary']['total_cases']} cases")
        else:
            role_notice()
            st.caption("Viewers can browse historical benchmark reports below.")

        if st.session_state.get("last_eval_report"):
            with st.container(border=True):
                st.markdown("#### Latest run")
                render_eval_report(st.session_state["last_eval_report"])

    st.markdown("#### 📚 Historical reports")
    reports = (safe_call(client.list_eval_reports, context="Eval reports", quiet=True) or {}).get("reports", [])
    if not reports:
        st.caption("No benchmark reports yet.")
        return
    hist = pd.DataFrame(
        [
            {
                "When": str(r.get("created_at", ""))[:19].replace("T", " "),
                "Dataset": r.get("dataset_name"),
                "Source": r.get("source_name"),
                "Cases": r["summary"].get("total_cases"),
                "Recall@K": r["summary"].get("context_recall_at_k"),
                "MRR": r["summary"].get("mrr"),
                "Citation acc.": r["summary"].get("citation_accuracy"),
                "Faithfulness": r["summary"].get("faithfulness_score"),
                "Grounding": r["summary"].get("grounding_score"),
                "Eval ID": r.get("eval_id"),
            }
            for r in reports
        ]
    )
    st.dataframe(hist, hide_index=True, width="stretch")
    if len(reports) > 1:
        trend = hist.sort_values("When")
        fig = px.line(
            trend.melt(id_vars=["When"], value_vars=["Recall@K", "MRR", "Citation acc.", "Grounding"]),
            x="When", y="value", color="variable", markers=True, title="Benchmark trend",
        )
        fig.update_layout(**_CHART_LAYOUT, xaxis_title=None, yaxis_title=None, legend_title=None)
        st.plotly_chart(fig, width="stretch", key="eval_trend")
    pick = st.selectbox("Open report", [r["eval_id"] for r in reports], key="eval_pick")
    if st.button("View report", key="eval_view_btn"):
        detail = safe_call(client.get_eval_report, pick, context="Report")
        if detail:
            with st.container(border=True):
                render_eval_report(detail)


def render() -> None:
    sources = load_sources()
    obs_tab, eval_tab = st.tabs(["📈 Observability", "🧪 RAG Benchmark"], key="obs_tabs", on_change="rerun")
    if obs_tab.open:
        with obs_tab:
            _observability()
    if eval_tab.open:
        with eval_tab:
            _evaluation(sources)
