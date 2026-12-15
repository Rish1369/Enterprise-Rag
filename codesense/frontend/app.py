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
from styles import BRAND_MARK_SVG, THEME_CSS, badge, badges, esc, health_badge, role_badge  # noqa: E402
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
        st.markdown(
            f"<div class='brand-lockup'>{BRAND_MARK_SVG}"
            "<div><div class='brand-title-sm'>CodeSense</div>"
            "<div class='card-muted'>Enterprise v3.0</div></div></div>",
            unsafe_allow_html=True,
        )

        tenant = current_tenant()
        user = current_user()
        with st.container(border=True):
            st.markdown(
                f"<div class='field-label'>Workspace</div>"
                f"<div><strong>{esc(tenant.get('name'))}</strong> "
                f"<span class='mono card-muted'>/{esc(tenant.get('slug'))}</span></div>"
                f"<div class='field-label' style='margin-top:0.65rem'>Account</div>"
                f"<div style='margin-bottom:0.35rem'>{esc(user.get('email'))}</div>"
                f"{role_badge(current_role())}",
                unsafe_allow_html=True,
            )

        with st.container(border=True):
            st.markdown("<div class='field-label'>Active source</div>", unsafe_allow_html=True)
            sources = load_sources()
            if sources:
                ids = [s["id"] for s in sources]
                current = st.session_state.get("active_source_id")
                if current not in ids:
                    current = ids[0]
                    st.session_state["active_source_id"] = current
                label = {s["id"]: f"{s['name']} ({s.get('status', 'ready')})" for s in sources}
                picked = st.selectbox(
                    "Source",
                    ids,
                    index=ids.index(current),
                    format_func=lambda i: label.get(i, i),
                    label_visibility="collapsed",
                    key=f"sidebar_source_{current}",
                )
                if picked != current:
                    st.session_state["active_source_id"] = picked
                    st.rerun()
            else:
                st.session_state.pop("active_source_id", None)
                st.caption("No sources indexed yet. Add one in Sources.")

        health = _health(api_url())
        with st.container(border=True):
            st.markdown("<div class='field-label'>Runtime health</div>", unsafe_allow_html=True)
            if health:
                db = health.get("database") or {}
                llm = (health.get("components") or {}).get("llm_provider") or {}
                db_label = f"Database: {db.get('backend', 'unknown')}" + (
                    " (pgvector)" if db.get("pgvector_enabled") else ""
                )
                llm_name = llm.get("model") or llm.get("provider") or "offline"
                st.markdown(
                    badges(
                        [
                            health_badge(health.get("status")),
                            badge(db_label, "cyan"),
                            badge(f"Model: {llm_name}", "indigo"),
                        ]
                    ),
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(health_badge("offline"), unsafe_allow_html=True)
                st.caption(f"Backend unreachable at {api_url()}")

        st.markdown("")
        if st.button("Sign out", width="stretch"):
            sign_out()
            st.rerun()
        st.caption(f"Endpoint: `{api_url()}`")


def main() -> None:
    if not is_authenticated():
        auth_view.render()
        return

    _sidebar()
    st.markdown(
        "<h1 class='brand-title'>CodeSense Enterprise</h1>"
        "<p class='brand-sub'>Ask grounded questions across your codebases and technical documents with hybrid search, knowledge graphs, and verified citations.</p>",
        unsafe_allow_html=True,
    )
    # Lazy tabs keep each rerun well within the per-user rate limit (60 req/min).
    views = [
        ("Chat", chat_workspace.render),
        ("Sources", sources_hub.render),
        ("Knowledge graph", graph_explorer.render),
        ("Observability & eval", observability_eval.render),
    ]
    tabs = st.tabs([label for label, _ in views], key="main_tab", on_change="rerun")
    for tab, (_, render) in zip(tabs, views):
        if tab.open:
            with tab:
                render()


main()
