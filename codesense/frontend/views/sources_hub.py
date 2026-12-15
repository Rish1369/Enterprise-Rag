"""Sources & async ingestion hub: GitHub repos, document uploads, live job tracking, and catalog."""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd
import streamlit as st

from api_client import JOB_STAGES, TERMINAL_JOB_STATES
from styles import badge, badges, esc, fmt_int, job_status_badge, kpi_band, section_header, source_status_badge
from views.common import (
    can_write,
    get_client,
    invalidate_sources,
    is_admin,
    load_sources,
    role_notice,
    safe_call,
)

POLL_INTERVAL_SECONDS = 2.0  # 30 req/min max per tracker — well under the 60 req/min limiter
UPLOAD_TYPES = ["pdf", "md", "markdown", "txt"]


# ---------------------------------------------------------------------- job tracking
def _track(job_id: str) -> None:
    tracked: List[str] = st.session_state.setdefault("tracked_jobs", [])
    st.session_state.pop(f"_job_done_{job_id}", None)
    if job_id not in tracked:
        tracked.append(job_id)
    invalidate_sources()


def stage_label(status: str) -> str:
    """`PARSING` -> `3/6 · Parsing`."""
    status = (status or "").upper()
    if status == "FAILED":
        return "Failed"
    try:
        idx = JOB_STAGES.index(status) + 1
    except ValueError:
        return status.title()
    return f"{idx}/{len(JOB_STAGES)} · {status.replace('_', ' ').title()}"


def summarize_job_stats(stats: Dict[str, Any]) -> List[str]:
    """Human-readable completion stats from a job's `stats` payload."""
    if not stats:
        return []
    out: List[str] = []
    files = stats.get("files") or {}
    if files:
        parts = [f"{k} {v}" for k, v in files.items() if isinstance(v, (int, float))]
        if parts:
            out.append("Files: " + ", ".join(parts))
    if "chunks_indexed" in stats:
        out.append(f"Chunks indexed: {fmt_int(stats.get('chunks_indexed'))} (total {fmt_int(stats.get('chunks_total'))})")
    graph = stats.get("graph") or {}
    if graph:
        out.append(f"Graph: {fmt_int(graph.get('nodes'))} nodes · {fmt_int(graph.get('edges'))} edges")
    if "semantic_cache_invalidated" in stats:
        out.append(f"Semantic cache invalidated: {fmt_int(stats.get('semantic_cache_invalidated'))}")
    if "duration_ms" in stats:
        out.append(f"Duration: {float(stats['duration_ms']) / 1000:.1f}s")
    return out


@st.fragment(run_every=POLL_INTERVAL_SECONDS)
def _job_tracker() -> None:
    tracked: List[str] = st.session_state.get("tracked_jobs", [])
    if not tracked:
        return
    client = get_client()
    st.markdown("<div class='panel-title'>Active ingestion jobs</div>", unsafe_allow_html=True)
    finished_now = False
    for job_id in list(tracked):
        job = safe_call(client.get_job, job_id, context=f"Job {job_id}", quiet=True)
        if job is None:
            continue
        status = str(job.get("status", "QUEUED")).upper()
        with st.container(border=True):
            c1, c2 = st.columns([4.5, 1], vertical_alignment="center")
            c1.markdown(
                f"{job_status_badge(status)} <span class='mono card-muted'>{esc(job_id)}</span> "
                f"<span class='card-muted'>{esc(job.get('target_uri', ''))}</span>",
                unsafe_allow_html=True,
            )
            if status in TERMINAL_JOB_STATES and c2.button("Dismiss", key=f"dismiss_{job_id}", width="stretch"):
                tracked.remove(job_id)
                st.rerun()
            progress = max(0, min(100, int(job.get("progress") or 0)))
            st.progress(progress / 100.0, text=f"{stage_label(status)} — {job.get('message', '')}")
            if status == "COMPLETED":
                for line in summarize_job_stats(job.get("stats") or {}):
                    st.caption(line)
            elif status == "FAILED":
                st.error(job.get("error_detail") or job.get("message") or "Ingestion failed.")
        if status in TERMINAL_JOB_STATES and not st.session_state.get(f"_job_done_{job_id}"):
            st.session_state[f"_job_done_{job_id}"] = True
            finished_now = True
            if status == "COMPLETED" and job.get("source_id"):
                st.session_state["active_source_id"] = job["source_id"]
    if finished_now:
        invalidate_sources()
        st.rerun()


# ---------------------------------------------------------------------- symmetrical ingestion cards
def _repo_card() -> None:
    with st.container(border=True):
        st.markdown("<div class='panel-title'>GitHub repository</div>", unsafe_allow_html=True)
        st.caption("Clone and incrementally index source code, AST symbols, and dependency graphs.")
        with st.form("repo_ingest_form", clear_on_submit=True):
            url = st.text_input("Repository URL", placeholder="https://github.com/owner/repo")
            c1, c2 = st.columns(2, gap="medium")
            branch = c1.text_input("Branch (optional)", placeholder="main")
            name = c2.text_input("Display name (optional)", placeholder="owner/repo")
            go = st.form_submit_button("Queue repository ingestion", type="primary", width="stretch")
        if go:
            if not url.strip():
                st.warning("Enter a repository URL.")
                return
            res = safe_call(get_client().ingest_repo, url, branch, name, context="Repository ingestion")
            if res:
                _track(res["job_id"])
                verb = "Created" if res.get("created_source") else "Re-indexing"
                st.success(f"Accepted (202): {verb} source `{res['source_id']}` (job `{res['job_id']}`)")


def _upload_card(sources: List[Dict[str, Any]]) -> None:
    with st.container(border=True):
        st.markdown("<div class='panel-title'>Upload documents</div>", unsafe_allow_html=True)
        st.caption("Ingest PDF, Markdown, or plain text documentation alongside your codebases.")
        upload_sources = [s for s in sources if s.get("source_type") == "document_upload"]
        with st.form("upload_ingest_form", clear_on_submit=True):
            files = st.file_uploader("Select files (.pdf, .md, .txt)", type=UPLOAD_TYPES, accept_multiple_files=True)
            c1, c2 = st.columns(2, gap="medium")
            options = ["New upload source"] + [f"{s['name']} ({s['id']})" for s in upload_sources]
            target = c1.selectbox("Target source", options)
            name = c2.text_input("Source name (optional)", placeholder="Engineering handbook")
            go = st.form_submit_button("Upload and index", type="primary", width="stretch")
        if go:
            if not files:
                st.warning("Choose at least one file.")
                return
            source_id = None
            if target != options[0]:
                source_id = upload_sources[options.index(target) - 1]["id"]
            payload = [(f.name, f.getvalue(), f.type) for f in files]
            res = safe_call(
                get_client().ingest_upload, payload, source_id=source_id, name=name.strip() or None, context="Upload"
            )
            if res:
                _track(res["job_id"])
                st.success(f"Accepted (202): {len(files)} file(s) queued (job `{res['job_id']}`)")


# ---------------------------------------------------------------------- history & catalog
def _job_history() -> None:
    st.markdown("<div class='panel-title'>Recent ingestion jobs</div>", unsafe_allow_html=True)
    client = get_client()
    data = safe_call(client.list_jobs, 25, context="Job history", quiet=True) or {}
    jobs = data.get("jobs", [])
    if not jobs:
        st.caption("No ingestion jobs recorded yet.")
        return
    with st.container(border=True):
        df = pd.DataFrame(
            [
                {
                    "Job": j["id"],
                    "Status": j.get("status"),
                    "Progress": int(j.get("progress") or 0),
                    "Type": j.get("source_type"),
                    "Target": j.get("target_uri"),
                    "Retries": j.get("retry_count", 0),
                    "Created": str(j.get("created_at", ""))[:19].replace("T", " "),
                    "Message": j.get("error_detail") or j.get("message"),
                }
                for j in jobs
            ]
        )
        st.dataframe(
            df,
            hide_index=True,
            width="stretch",
            column_config={"Progress": st.column_config.ProgressColumn("Progress", min_value=0, max_value=100, format="%d%%")},
        )
        failed = [j for j in jobs if str(j.get("status")).upper() == "FAILED"]
        if failed:
            if not can_write():
                st.caption("Failed jobs can be retried by Developers and Admins.")
                return
            c1, c2 = st.columns([4, 1], vertical_alignment="bottom")
            pick = c1.selectbox("Retry a failed job", [j["id"] for j in failed], key="retry_pick")
            if c2.button("Retry job", width="stretch"):
                res = safe_call(client.retry_job, pick, context="Retry")
                if res:
                    _track(res.get("job_id") or pick)
                    st.success(f"Job requeued: `{res.get('job_id') or pick}`")
                    st.rerun()


@st.dialog("Delete source")
def _confirm_delete(source: Dict[str, Any]) -> None:
    st.warning(
        f"This permanently removes **{source['name']}** and cascades across PostgreSQL, pgvector, "
        "BM25, the knowledge graph, semantic cache, and local files."
    )
    confirm = st.text_input("Type the source name to confirm")
    if st.button("Delete permanently", type="primary", disabled=confirm.strip() != source["name"]):
        res = safe_call(get_client().delete_source, source["id"], context="Delete source")
        if res is not None:
            invalidate_sources()
            if st.session_state.get("active_source_id") == source["id"]:
                st.session_state.pop("active_source_id", None)
            st.toast(f"Deleted {source['name']}.")
            st.rerun()


def _source_catalog(sources: List[Dict[str, Any]]) -> None:
    st.markdown("<div class='panel-title'>Indexed source catalog</div>", unsafe_allow_html=True)
    if not sources:
        st.info("No sources indexed yet. Queue a GitHub repository or upload documents above.")
        return
    client = get_client()
    for s in sources:
        with st.container(border=True):
            c1, c2 = st.columns([4.8, 1.4], vertical_alignment="top")
            with c1:
                st.markdown(
                    f"<div class='panel-title' style='margin-bottom:0.2rem'>{esc(s['name'])}</div>"
                    + badges(
                        [
                            source_status_badge(s.get("status")),
                            badge(s.get("source_type", "").replace("_", " "), "cyan"),
                            badge(f"{fmt_int(s.get('file_count'))} files", "slate"),
                            badge(f"{fmt_int(s.get('chunk_count'))} chunks", "slate"),
                            badge(f"{fmt_int(s.get('symbol_count'))} symbols", "slate"),
                        ]
                    )
                    + f"<div class='card-muted mono'>{esc(s.get('uri', ''))} ({esc(s['id'])})</div>",
                    unsafe_allow_html=True,
                )
            with c2:
                is_active = st.session_state.get("active_source_id") == s["id"]
                if st.button(
                    "Active" if is_active else "Set active",
                    key=f"activate_{s['id']}",
                    disabled=is_active,
                    type="primary" if not is_active else "secondary",
                    width="stretch",
                ):
                    st.session_state["active_source_id"] = s["id"]
                    st.rerun()
                if is_admin() and st.button("Delete", key=f"del_{s['id']}", width="stretch"):
                    _confirm_delete(s)
            with st.expander("Indexed files and SHA-256 hashes"):
                if st.toggle("Load file inventory", key=f"docs_toggle_{s['id']}"):
                    docs = (safe_call(client.list_documents, s["id"], context="Documents") or {}).get("documents", [])
                    if docs:
                        st.dataframe(
                            pd.DataFrame(
                                [
                                    {
                                        "Path": d["path"],
                                        "Language": d.get("language"),
                                        "Chunks": d.get("chunk_count"),
                                        "Chars": d.get("char_count"),
                                        "SHA-256": d.get("content_hash"),
                                        "Updated": str(d.get("updated_at", ""))[:19].replace("T", " "),
                                    }
                                    for d in docs
                                ]
                            ),
                            hide_index=True,
                            width="stretch",
                        )
                    else:
                        st.caption("No documents indexed for this source.")


# ---------------------------------------------------------------------- entry
def render() -> None:
    client = get_client()
    sources = load_sources(client)

    st.markdown(
        section_header(
            "Sources and ingestion",
            "Connect repositories or upload technical documents. Incremental SHA-256 hashing skips unchanged files automatically.",
        ),
        unsafe_allow_html=True,
    )
    total_files = sum(int(s.get("file_count") or 0) for s in sources)
    total_chunks = sum(int(s.get("chunk_count") or 0) for s in sources)
    total_symbols = sum(int(s.get("symbol_count") or 0) for s in sources)
    ready_count = sum(1 for s in sources if str(s.get("status", "")).lower() == "ready")
    st.markdown(
        kpi_band(
            [
                ("Indexed chunks", fmt_int(total_chunks), f"Across {fmt_int(total_files)} files"),
                ("Knowledge sources", fmt_int(len(sources)), f"{fmt_int(ready_count)} ready for retrieval"),
                ("AST symbols", fmt_int(total_symbols), "Functions, classes, modules"),
                ("Active source", (next((s["name"] for s in sources if s["id"] == st.session_state.get("active_source_id")), None) or "None")[:22], "Selected in workspace"),
            ],
            featured_index=0,
        ),
        unsafe_allow_html=True,
    )
    if can_write():
        c1, c2 = st.columns(2, gap="large")
        with c1:
            _repo_card()
        with c2:
            _upload_card(sources)
    else:
        role_notice()

    _job_tracker()
    st.divider()
    _source_catalog(sources)
    st.divider()
    _job_history()
