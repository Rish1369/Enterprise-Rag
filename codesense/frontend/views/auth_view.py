"""Login / register console with one-click demo accounts."""

from __future__ import annotations

import streamlit as st

from api_client import APIError, CodeSenseAPIClient
from views.common import _shared_http, api_url, show_error, sign_in

DEMO_ACCOUNTS = (
    ("admin", "Demo Admin", "admin@codesense.dev", "admin123", "Full access · tenants, audit, metrics, delete"),
    ("developer", "Demo Developer", "dev@codesense.dev", "dev12345", "Ingest, retry, query, graph, eval"),
    ("viewer", "Demo Viewer", "viewer@codesense.dev", "viewer123", "Read-only · query, graph, reports"),
)


def _client() -> CodeSenseAPIClient:
    return CodeSenseAPIClient(base_url=api_url(), http=_shared_http())


def _do_login(email: str, password: str) -> None:
    try:
        result = _client().login(email.strip(), password)
    except APIError as err:
        if err.kind == "auth":
            st.error("🔐 Invalid email or password.")
        else:
            show_error(err, "Sign-in failed")
        return
    sign_in(result)
    st.toast(f"Welcome, {result['user'].get('full_name') or result['user']['email']}!", icon="👋")
    st.rerun()


def render() -> None:
    notice = st.session_state.pop("auth_notice", None)

    _, center, _ = st.columns([1, 2.2, 1])
    with center:
        st.markdown(
            "<div class='auth-hero'><span class='brand-title'>🧠 CodeSense Enterprise</span>"
            "<div class='brand-sub'>Agentic GraphRAG console · multi-tenant · v3.0</div></div>",
            unsafe_allow_html=True,
        )
        if notice:
            st.warning(notice)

        st.markdown("##### ⚡ One-click demo access")
        cols = st.columns(3)
        for col, (role, label, email, pw, caption) in zip(cols, DEMO_ACCOUNTS):
            with col:
                if st.button(label, key=f"demo_{role}", width="stretch", type="primary" if role == "admin" else "secondary"):
                    _do_login(email, pw)
                st.caption(f"`{email}`  \n{caption}")

        st.markdown("")
        tab_login, tab_register = st.tabs(["🔑 Sign In", "🏢 Create / Join Workspace"])

        with tab_login:
            with st.form("login_form", clear_on_submit=False):
                email = st.text_input("Email", placeholder="you@company.com")
                password = st.text_input("Password", type="password")
                submitted = st.form_submit_button("Sign In", type="primary", width="stretch")
            if submitted:
                if not email or not password:
                    st.warning("Enter both email and password.")
                else:
                    _do_login(email, password)

        with tab_register:
            st.caption(
                "Enter a **new workspace slug** to provision an isolated tenant (you become its admin), "
                "or an **existing slug** to join it. Leave blank to join the default workspace."
            )
            with st.form("register_form"):
                c1, c2 = st.columns(2)
                full_name = c1.text_input("Full name")
                reg_email = c2.text_input("Email ")
                reg_pw = st.text_input("Password (min 6 chars)", type="password")
                c3, c4 = st.columns(2)
                tenant_slug = c3.text_input("Workspace slug", placeholder="acme-corp")
                tenant_name = c4.text_input("Workspace name (new tenants)", placeholder="Acme Corp")
                role = st.selectbox(
                    "Requested role",
                    ["(default)", "viewer", "developer", "admin"],
                    help="Admin is only granted when you create a brand-new workspace.",
                )
                reg_submit = st.form_submit_button("Create account", type="primary", width="stretch")
            if reg_submit:
                if not (full_name and reg_email and reg_pw):
                    st.warning("Full name, email and password are required.")
                elif len(reg_pw) < 6:
                    st.warning("Password must be at least 6 characters.")
                else:
                    try:
                        result = _client().register(
                            email=reg_email.strip(),
                            password=reg_pw,
                            full_name=full_name.strip(),
                            tenant_slug=tenant_slug.strip().lower() or None,
                            tenant_name=tenant_name.strip() or None,
                            role=None if role == "(default)" else role,
                        )
                    except APIError as err:
                        show_error(err, "Registration failed")
                    else:
                        sign_in(result)
                        st.toast(f"Workspace '{result['tenant']['name']}' ready!", icon="🏢")
                        st.rerun()

        st.caption(f"Backend: `{api_url()}`")
