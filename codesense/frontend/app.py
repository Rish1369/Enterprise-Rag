"""CodeSense Enterprise v3.0 — Streamlit Enterprise RAG Console (entrypoint).

Run:  streamlit run codesense/frontend/app.py
Env:  API_URL (default http://127.0.0.1:8000)
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Optional

import streamlit as st

FRONTEND_DIR = Path(__file__).resolve().parent
if str(FRONTEND_DIR) not in sys.path:
    sys.path.insert(0, str(FRONTEND_DIR))

from api_client import APIError, CodeSenseAPIClient  # noqa: E402
from styles import THEME_CSS, badge, badges, esc, health_badge, role_badge  # noqa: E402
from views import auth_view, chat_workspace, graph_explorer, observability_eval, sources_hub  # noqa: E402
from views.common import (  # noqa: E402
    _shared_http,
    api_url,
    current_role,
    current_tenant,
    current_user,
    is_authenticated,
    load_sources,
    sign_out,
)

st.set_page_config(
    page_title="CodeSense Enterprise | Agentic RAG Console",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(THEME_CSS, unsafe_allow_html=True)


@st.cache_data(ttl=15, show_spinner=False)
def _health(base_url: str) -> Optional[Dict[str, Any]]:
    try:
        return CodeSenseAPIClient(base_url=base_url, http=_shared_http()).health()
    except APIError:
        return None


def _sidebar() -> None:
    with st.sidebar:
        st.markdown("<span class='brand-title' style='font-size:1.6rem'>🧠 CodeSense</span>", unsafe_allow_html=True)
        st.markdown(badges([badge("Enterprise v3.0", "violet")]), unsafe_allow_html=True)

        tenant = current_tenant()
        user = current_user()
        with st.container(border=True):
            st.markdown(
                f"<div class='card-muted'>WORKSPACE</div><b>{esc(tenant.get('name'))}</b> "
                f"<span class='mono card-muted'>/{esc(tenant.get('slug'))}</span>"
                f"<div style='margin-top:0.5rem' class='card-muted'>SIGNED IN</div>"
                f"<div>{esc(user.get('email'))}</div>{role_badge(current_role())}",
                unsafe_allow_html=True,
            )

        health = _health(api_url())
        if health:
            db = health.get("database") or {}
            llm = (health.get("components") or {}).get("llm_provider") or {}
            st.markdown(
                badges(
                    [
                        health_badge(health.get("status")),
                        badge(f"DB {db.get('backend', '?')}{' + pgvector' if db.get('pgvector_enabled') else ''}", "cyan"),
                        badge(f"LLM {llm.get('provider', '?')}", "indigo"),
                    ]
                ),
                unsafe_allow_html=True,
            )
        else:
            st.markdown(health_badge("offline"), unsafe_allow_html=True)
            st.caption(f"Backend unreachable at `{api_url()}`")

        st.markdown("##### 📚 Active source")
        sources = load_sources()
        if sources:
            ids = [s["id"] for s in sources]
            current = st.session_state.get("active_source_id")
            if current not in ids:
                current = ids[0]
                st.session_state["active_source_id"] = current
            label = {s["id"]: f"{s['name']} · {s.get('status', '')}" for s in sources}
            picked = st.selectbox(
                "Source", ids, index=ids.index(current), format_func=lambda i: label.get(i, i),
                label_visibility="collapsed", key=f"sidebar_source_{current}",
            )
            if picked != current:
                st.session_state["active_source_id"] = picked
                st.rerun()
        else:
            st.session_state.pop("active_source_id", None)
            st.caption("No sources yet — ingest one in **Sources Hub**.")

        st.divider()
        if st.button("↩ Sign out / switch account", width="stretch"):
            sign_out()
            st.rerun()
        st.caption(f"API: `{api_url()}`")


def main() -> None:
    if not is_authenticated():
        auth_view.render()
        return

    _sidebar()
    st.markdown(
        "<span class='brand-title'>Enterprise RAG Console</span>"
        "<div class='brand-sub'>Agentic GraphRAG · pgvector + BM25 + Knowledge Graph · semantic cache · guardrails</div>",
        unsafe_allow_html=True,
    )
    # Lazy tabs: only the selected tab executes, keeping each rerun to a handful of API calls
    # (the backend rate-limits each user to 60 requests/minute).
    views = [
        ("💬 Chat Workspace", chat_workspace.render),
        ("📥 Sources Hub", sources_hub.render),
        ("🕸️ Graph Explorer", graph_explorer.render),
        ("📈 Observability & Eval", observability_eval.render),
    ]
    tabs = st.tabs([label for label, _ in views], key="main_tab", on_change="rerun")
    for tab, (_, render) in zip(tabs, views):
        if tab.open:
            with tab:
                render()


main()
