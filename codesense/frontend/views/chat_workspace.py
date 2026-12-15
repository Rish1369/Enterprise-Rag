"""Agentic RAG chat workspace: live SSE streaming, trace inspection, citations, and STM/LTM memory."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import streamlit as st

from api_client import APIError, StreamResult
from styles import badge, badges, esc, fmt_float, fmt_pct, section_header, telemetry_badges, trace_row
from views.common import get_client, load_sources, require_source, safe_call, show_error

STRATEGIES = {
    "Auto (agentic routing)": None,
    "Hybrid (pgvector + BM25)": "hybrid",
    "Vector only (pgvector)": "vector_only",
    "Graph first (GraphRAG)": "graph_first",
    "Hybrid + graph": "hybrid_plus_graph",
}
NEW_SESSION = "New conversation"

_CODE_LANGS = {
    "python", "javascript", "typescript", "java", "go", "rust", "c", "cpp", "csharp", "ruby", "php",
    "kotlin", "swift", "scala", "bash", "shell", "sql", "yaml", "json", "toml", "markdown", "html", "css",
}


# ---------------------------------------------------------------------- trace rendering
def trace_html(event: str, data: Dict[str, Any]) -> str:
    """One trace row for an SSE stage event (also used to replay stored traces)."""
    if not data:
        return ""
    if event == "intent":
        sig = data.get("signals") or {}
        ents = sig.get("matched_entities") or sig.get("entities") if isinstance(sig, dict) else None
        ent_html = f" — entities: {esc(', '.join(map(str, ents[:6])))}" if ents else ""
        return trace_row(
            "Intent",
            f"<b>{esc(data.get('intent'))}</b> (confidence {fmt_float(data.get('confidence'))}){ent_html}",
        )
    if event == "plan":
        body = (
            f"strategy <b>{esc(data.get('strategy'))}</b>, "
            f"top-k {esc(data.get('top_k'))}, "
            f"alpha {fmt_float(data.get('alpha'))}, "
            f"hops {esc(data.get('graph_hops'))}, "
            f"reranker {'on' if data.get('use_reranker') else 'off'}"
        )
        if data.get("was_rewritten"):
            body += f"<br/>Rewritten query: <i>{esc(data.get('rewritten_query'))}</i>"
        if data.get("expansions"):
            body += f"<br/>Expansions: {esc(', '.join(map(str, data['expansions'][:6])))}"
        if data.get("sub_queries") and len(data["sub_queries"]) > 1:
            body += f"<br/>Sub-queries: {esc(' | '.join(map(str, data['sub_queries'][:4])))}"
        if data.get("entities"):
            body += f"<br/>Graph entities: {esc(', '.join(map(str, data['entities'][:6])))}"
        return trace_row("Plan", body)
    if event == "retrieval":
        if data.get("skipped_due_to_cache"):
            return trace_row("Retrieval", "Skipped — answered directly from semantic cache.")
        if data.get("skipped_due_to_guardrail"):
            return trace_row("Retrieval", "Skipped — input guardrail blocked the request.")
        return trace_row(
            "Retrieval",
            f"Vector <b>{esc(data.get('vector_count', 0))}</b>, "
            f"graph <b>{esc(data.get('graph_count', 0))}</b>, "
            f"fused <b>{esc(data.get('fused_count', 0))}</b>",
        )
    if event == "cache":
        if data.get("hit"):
            sim = data.get("similarity")
            return trace_row(
                "Cache",
                f"<b>Hit</b> (similarity {fmt_float(sim, 3)}, total hits {esc(data.get('hit_count', 0))})",
            )
        return trace_row("Cache", "Miss — running live retrieval and synthesis.")
    if event == "guardrail":
        inp = data.get("input") or {}
        if data.get("blocked") or inp.get("blocked"):
            rules = ", ".join(map(str, inp.get("matched_rules") or [])) or "injection heuristics"
            return trace_row(
                "Guardrail",
                f"<b>Blocked</b> (risk {fmt_float(inp.get('risk_score'))}, rules: {esc(rules)})",
            )
        return trace_row("Guardrail", f"Input passed (risk {fmt_float(inp.get('risk_score'))})")
    if event == "citations_meta":
        red = int(data.get("redaction_count") or 0)
        red_html = f", <b>{red} redaction(s)</b>" if red else ""
        ver = data.get("verified_citations")
        unver = data.get("unverified_citations")
        v_count = len(ver) if isinstance(ver, list) else (ver or 0)
        u_count = len(unver) if isinstance(unver, list) else (unver or 0)
        return trace_row(
            "Verify",
            f"Grounding {fmt_float(data.get('grounding_score'))}, citation accuracy "
            f"{fmt_pct(data.get('citation_accuracy'), 0)}, verified {esc(v_count)} / unverified {esc(u_count)}{red_html}",
        )
    return ""


_TRACE_ORDER = ("intent", "plan", "retrieval", "cache", "guardrail", "citations_meta")


def render_trace(trace: Dict[str, Any]) -> None:
    rows = [trace_html(k, trace.get(k) or {}) for k in _TRACE_ORDER]
    rows = [r for r in rows if r]
    if rows:
        with st.expander("Agentic reasoning trace", expanded=False):
            st.markdown("".join(rows), unsafe_allow_html=True)


def render_citations(citations: List[Dict[str, Any]]) -> None:
    if not citations:
        return
    with st.expander(f"Grounded citations ({len(citations)})", expanded=False):
        for c in citations:
            lang = str(c.get("language") or "text").lower()
            head = (
                f"<span class='cite-ref'>{esc(c.get('ref') or c.get('file_path'))}</span> "
                + badge(c.get("scope", "module"), "slate")
                + badge(f"Score {fmt_float(c.get('score'), 3)}", "violet")
            )
            if c.get("graph_path"):
                head += f"<div class='card-muted'>Graph path: {esc(c['graph_path'])}</div>"
            st.markdown(head, unsafe_allow_html=True)
            if c.get("preview"):
                st.code(c["preview"], language=lang if lang in _CODE_LANGS else None, line_numbers=False)


def render_assistant(msg: Dict[str, Any]) -> None:
    trace = msg.get("trace") or {}
    if trace:
        render_trace(trace)
    st.markdown(msg.get("content") or "_(empty response)_")
    tele = msg.get("telemetry") or {}
    if tele:
        st.markdown(telemetry_badges(tele), unsafe_allow_html=True)
    render_citations(msg.get("citations") or [])


def history_to_messages(detail: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Convert `GET /sessions/{id}` payload to the chat display format."""
    out = []
    for m in detail.get("messages", []):
        role = m.get("role", "assistant")
        if role not in ("user", "assistant"):
            continue
        out.append(
            {
                "role": role,
                "content": m.get("content", ""),
                "citations": m.get("citations") or [],
                "telemetry": (m.get("metadata") or {}) if role == "assistant" else {},
            }
        )
    return out


# ---------------------------------------------------------------------- sessions & memory
def _messages() -> List[Dict[str, Any]]:
    return st.session_state.setdefault("chat_messages", [])


def _switch_session(session_id: Optional[str]) -> None:
    st.session_state["chat_session_id"] = session_id
    if session_id is None:
        st.session_state["chat_messages"] = []
        return
    detail = safe_call(get_client().get_session, session_id, context="Load session")
    st.session_state["chat_messages"] = history_to_messages(detail or {})


def _session_bar(source: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    client = get_client()
    sessions = (safe_call(client.list_sessions, quiet=True) or {}).get("sessions", [])
    current = st.session_state.get("chat_session_id")
    labels = [NEW_SESSION] + [
        f"{s['title'][:46]} ({s.get('turn_count', 0)} turns)" for s in sessions
    ]
    ids = [None] + [s["id"] for s in sessions]
    idx = ids.index(current) if current in ids else 0

    with st.container(border=True):
        c1, c2 = st.columns([4.5, 1], vertical_alignment="bottom")
        picked = c1.selectbox("Conversation history", labels, index=idx, key=f"sess_pick_{current}")
        picked_id = ids[labels.index(picked)]
        if picked_id != current:
            _switch_session(picked_id)
            st.rerun()
        if current:
            if c2.button("Delete", help="Delete this conversation", width="stretch"):
                if safe_call(client.delete_session, current, context="Delete session") is not None:
                    _switch_session(None)
                    st.rerun()
        else:
            c2.button("Delete", disabled=True, width="stretch", key="sess_del_disabled")

        session = next((s for s in sessions if s["id"] == current), None)
        if session and session.get("rolling_summary"):
            st.markdown(
                badges([badge("Short-term memory compacted", "amber")]),
                unsafe_allow_html=True,
            )
            with st.expander("View rolling summary"):
                st.write(session["rolling_summary"])
        if session and session.get("source_id") and session["source_id"] != source["id"]:
            st.caption("This conversation started on a different source.")
    return session


def _ltm_panel() -> None:
    with st.container(border=True):
        st.markdown("<div class='panel-title'>Long-term memory</div>", unsafe_allow_html=True)
        client = get_client()
        mems = (safe_call(client.list_memories, quiet=True) or {}).get("memories", [])
        if not mems:
            st.caption("Preferences stated in chat (for example, 'I prefer concise Python examples') are saved here automatically.")
            return
        for m in mems:
            c1, c2 = st.columns([5, 1], vertical_alignment="center")
            c1.markdown(
                f"<div><strong>{esc(m['memory_value'])}</strong></div>"
                + badges([badge(m.get("category", "general"), "cyan"), badge(f"Conf {fmt_float(m.get('confidence'))}", "slate")]),
                unsafe_allow_html=True,
            )
            if c2.button("Remove", key=f"ltm_del_{m['id']}", help="Forget this memory"):
                safe_call(client.delete_memory, m["id"], context="Delete memory")
                st.rerun()
        if st.button("Clear all memories", key="ltm_clear", width="stretch"):
            safe_call(client.clear_memories, context="Clear memories")
            st.rerun()


# ---------------------------------------------------------------------- streaming turn
def _stream_turn(source_id: str, question: str, top_k: int, strategy: Optional[str]) -> None:
    client = get_client()
    with st.chat_message("assistant"):
        status = st.status("Running agentic pipeline...", expanded=True)
        answer_ph = st.empty()
        result = StreamResult()
        try:
            for evt in client.stream_query(
                source_id,
                question,
                session_id=st.session_state.get("chat_session_id"),
                top_k=top_k,
                strategy_override=strategy,
            ):
                result.apply(evt)
                if evt.event == "token":
                    answer_ph.markdown(result.answer + " |")
                elif evt.event == "citations":
                    meta = {k: v for k, v in result.citations.items() if k != "citations"}
                    status.markdown(trace_html("citations_meta", meta), unsafe_allow_html=True)
                elif evt.event in _TRACE_ORDER:
                    status.markdown(trace_html(evt.event, result.__dict__[evt.event]), unsafe_allow_html=True)
                    status.update(label=f"Pipeline stage: {evt.event}")
        except APIError as err:
            status.update(label="Request failed", state="error", expanded=False)
            show_error(err, "Query")
            return

        blocked = bool(result.done.get("blocked") or result.guardrail.get("blocked"))
        status.update(
            label="Blocked by input guardrail" if blocked else "Agentic reasoning trace",
            state="error" if blocked else "complete",
            expanded=False,
        )
        answer_ph.markdown(result.answer or "_(empty response)_")
        msg = result.as_message()
        st.markdown(telemetry_badges(msg["telemetry"]), unsafe_allow_html=True)
        render_citations(msg["citations"])

    _messages().append(msg)
    new_sid = result.done.get("session_id")
    if new_sid and new_sid != st.session_state.get("chat_session_id"):
        st.session_state["chat_session_id"] = new_sid
        st.rerun()


# ---------------------------------------------------------------------- entry
def render() -> None:
    sources = load_sources()
    st.markdown(
        section_header(
            "Agentic workspace",
            "Conversational Q&A with dynamic strategy routing, knowledge graph traversal, semantic caching, and grounded citations.",
        ),
        unsafe_allow_html=True,
    )
    source = require_source(sources)
    if source is None:
        return

    left, right = st.columns([2.8, 1.2], gap="large")
    with right:
        with st.container(border=True):
            st.markdown("<div class='panel-title'>Retrieval settings</div>", unsafe_allow_html=True)
            st.markdown(
                badges(
                    [
                        badge(f"Source: {source['name']}", "indigo"),
                        badge(source.get("source_type", "source").replace("_", " "), "cyan"),
                    ]
                ),
                unsafe_allow_html=True,
            )
            top_k = st.slider("Context chunks (Top-K)", 1, 15, 6, key="chat_top_k")
            strategy_label = st.selectbox("Retrieval strategy", list(STRATEGIES), key="chat_strategy")
            st.caption("Auto routes between hybrid search, dense vector search, and GraphRAG based on your question.")
        _ltm_panel()

    with left:
        _session_bar(source)

        queued_prompt: Optional[str] = None
        if not _messages():
            st.markdown(
                f"<div class='chat-empty'>"
                f"<h3 class='chat-empty-title'>What would you like to explore in {esc(source['name'])}?</h3>"
                f"<p class='chat-empty-sub'>Every answer is grounded in retrieved files and verified against exact line ranges.</p>"
                f"</div>",
                unsafe_allow_html=True,
            )
            starters = [
                "Give me an architectural overview of this source",
                "Which modules are the main entry points?",
                "Explain the key classes and how they interact",
            ]
            s_cols = st.columns(3, gap="medium")
            for idx, (col, prompt_text) in enumerate(zip(s_cols, starters)):
                if col.button(prompt_text, key=f"starter_{idx}", width="stretch"):
                    queued_prompt = prompt_text

        for msg in _messages():
            with st.chat_message(msg["role"]):
                if msg["role"] == "user":
                    st.markdown(msg["content"])
                else:
                    render_assistant(msg)

    question = st.chat_input(f"Ask a question about {source['name']}...") or queued_prompt
    if question:
        with left:
            _messages().append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)
            _stream_turn(source["id"], question, top_k, STRATEGIES[strategy_label])
