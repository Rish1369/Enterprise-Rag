"""Symmetrical Claude-inspired login and workspace provisioning console."""

from __future__ import annotations

import streamlit as st

from api_client import APIError, CodeSenseAPIClient
from styles import BRAND_MARK_SVG, esc, role_badge
from views.common import _shared_http, api_url, show_error, sign_in

DEMO_ACCOUNTS = (
    ("admin", "Workspace Admin", "admin@codesense.dev", "admin123", "Manage tenants, audit logs, metrics, ingestion, and deletion."),
    ("developer", "Developer", "dev@codesense.dev", "dev12345", "Ingest repositories and docs, retry jobs, query, and benchmark."),
    ("viewer", "Viewer", "viewer@codesense.dev", "viewer123", "Read-only access to chat, knowledge graph, and benchmark reports."),
)


def _client() -> CodeSenseAPIClient:
    return CodeSenseAPIClient(base_url=api_url(), http=_shared_http())


def _do_login(email: str, password: str) -> None:
    try:
        result = _client().login(email.strip(), password)
    except APIError as err:
        if err.kind == "auth":
            st.error("Invalid email or password.")
        else:
            show_error(err, "Sign-in failed")
        return
    sign_in(result)
    st.toast(f"Signed in as {result['user'].get('full_name') or result['user']['email']}.")
    st.rerun()


def render() -> None:
    notice = st.session_state.pop("auth_notice", None)

    _, center, _ = st.columns([0.8, 2.8, 0.8])
    with center:
        st.markdown(
            f"<div class='auth-hero'>"
            f"<div style='display:flex;justify-content:center'>{BRAND_MARK_SVG}</div>"
            f"<h1 class='brand-title'>CodeSense Enterprise</h1>"
            f"<p class='brand-sub'>Multi-tenant Agentic GraphRAG for your repositories and engineering documentation.</p>"
            f"</div>",
            unsafe_allow_html=True,
        )
        if notice:
            st.warning(notice)

        st.markdown("<div class='panel-title'>Quick demo access</div>", unsafe_allow_html=True)
        cols = st.columns(3, gap="medium")
        for col, (role, label, email, pw, desc) in zip(cols, DEMO_ACCOUNTS):
            with col:
                with st.container(border=True):
                    st.markdown(
                        f"<div class='demo-card-head'>{esc(label)}</div>"
                        f"<div style='margin-bottom:0.45rem'>{role_badge(role)}</div>"
                        f"<div class='demo-card-email'>{esc(email)}</div>"
                        f"<div class='demo-card-desc'>{esc(desc)}</div>",
                        unsafe_allow_html=True,
                    )
                    if st.button(
                        f"Continue as {role.capitalize()}",
                        key=f"demo_{role}",
                        width="stretch",
                        type="primary" if role == "admin" else "secondary",
                    ):
                        _do_login(email, pw)

        st.markdown("")
        with st.container(border=True):
            tab_login, tab_register = st.tabs(["Sign in", "Create or join workspace"])

            with tab_login:
                with st.form("login_form", clear_on_submit=False):
                    c1, c2 = st.columns(2, gap="medium")
                    email = c1.text_input("Email", placeholder="you@company.com")
                    password = c2.text_input("Password", type="password", placeholder="Enter password")
                    submitted = st.form_submit_button("Sign in", type="primary", width="stretch")
                if submitted:
                    if not email or not password:
                        st.warning("Enter both email and password.")
                    else:
                        _do_login(email, password)

            with tab_register:
                st.caption(
                    "Enter a new workspace slug to provision an isolated tenant as its Admin, "
                    "or an existing slug to join that workspace."
                )
                with st.form("register_form"):
                    c1, c2 = st.columns(2, gap="medium")
                    full_name = c1.text_input("Full name", placeholder="Alex Rivera")
                    reg_email = c2.text_input("Email ", placeholder="alex@company.com")
                    c3, c4 = st.columns(2, gap="medium")
                    reg_pw = c3.text_input("Password (min 6 characters)", type="password")
                    role = c4.selectbox(
                        "Requested role",
                        ["(default)", "viewer", "developer", "admin"],
                        help="Admin is granted automatically when provisioning a new workspace.",
                    )
                    c5, c6 = st.columns(2, gap="medium")
                    tenant_slug = c5.text_input("Workspace slug", placeholder="acme-corp")
                    tenant_name = c6.text_input("Workspace name (for new workspaces)", placeholder="Acme Corp")
                    reg_submit = st.form_submit_button("Create account", type="primary", width="stretch")
                if reg_submit:
                    if not (full_name and reg_email and reg_pw):
                        st.warning("Full name, email, and password are required.")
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
                            st.toast(f"Workspace '{result['tenant']['name']}' is ready.")
                            st.rerun()

        st.caption(f"Connected backend: `{api_url()}`")
