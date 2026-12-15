"""Shared session-state, client factory, RBAC helpers and error banners for all views."""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional, TypeVar

import httpx
import streamlit as st

from api_client import DEFAULT_API_URL, APIError, CodeSenseAPIClient

T = TypeVar("T")

WRITE_ROLES = {"developer", "admin"}


@st.cache_resource(show_spinner=False)
def _shared_http() -> httpx.Client:
    """One pooled HTTP client per Streamlit server process (auth headers are per-request)."""
    return httpx.Client(timeout=30.0)


def api_url() -> str:
    return st.session_state.get("api_url") or DEFAULT_API_URL


def get_client() -> CodeSenseAPIClient:
    auth = st.session_state.get("auth") or {}
    tenant = auth.get("tenant") or {}
    return CodeSenseAPIClient(
        base_url=api_url(),
        token=auth.get("access_token"),
        tenant_id=tenant.get("id"),
        http=_shared_http(),
    )


# ---------------------------------------------------------------------- auth state
def is_authenticated() -> bool:
    return bool((st.session_state.get("auth") or {}).get("access_token"))


def current_user() -> Dict[str, Any]:
    return (st.session_state.get("auth") or {}).get("user") or {}


def current_tenant() -> Dict[str, Any]:
    return (st.session_state.get("auth") or {}).get("tenant") or {}


def current_role() -> str:
    return str(current_user().get("role") or "viewer").lower()


def can_write() -> bool:
    return current_role() in WRITE_ROLES


def is_admin() -> bool:
    return current_role() == "admin"


_SESSION_KEYS_TO_RESET = (
    "auth",
    "active_source_id",
    "tracked_jobs",
    "chat_session_id",
    "chat_messages",
    "graph_focus",
    "last_eval_report",
    "_sources_cache",
)


def sign_in(token_response: Dict[str, Any]) -> None:
    for key in _SESSION_KEYS_TO_RESET:
        st.session_state.pop(key, None)
    st.session_state["auth"] = token_response


def sign_out(notice: Optional[str] = None) -> None:
    for key in _SESSION_KEYS_TO_RESET:
        st.session_state.pop(key, None)
    if notice:
        st.session_state["auth_notice"] = notice


# ---------------------------------------------------------------------- error handling
def show_error(err: APIError, context: str = "") -> None:
    """Render an `APIError` as a clean banner. A 401 signs the user out and re-prompts login."""
    prefix = f"{context}: " if context else ""
    if err.kind == "auth" and is_authenticated():
        sign_out("Your session expired. Please sign in again.")
        st.rerun()
    elif err.kind == "auth":
        st.error(f"🔐 {prefix}{err.message}")
    elif err.kind == "forbidden":
        st.warning(
            f"🔒 {prefix}Your role (**{current_role().upper()}**) cannot perform this action. {err.message}"
        )
    elif err.kind == "rate_limited":
        wait = f" Please wait {err.retry_after}s and try again." if err.retry_after else ""
        st.warning(f"⏳ {prefix}Rate limit reached (60 requests/min).{wait}")
    elif err.kind == "conflict":
        st.info(f"⚠️ {prefix}{err.message}")
    elif err.kind == "not_found":
        st.info(f"🔎 {prefix}{err.message}")
    elif err.kind == "unavailable":
        st.error(f"📡 {prefix}{err.message}")
    else:
        st.error(f"❌ {prefix}{err.message}")


def safe_call(fn: Callable[..., T], *args: Any, context: str = "", quiet: bool = False, **kwargs: Any) -> Optional[T]:
    """Run an API call; on failure render a banner (unless `quiet`) and return None."""
    try:
        return fn(*args, **kwargs)
    except APIError as err:
        if not quiet or err.kind == "auth":
            show_error(err, context)
        return None


def role_notice(required: str = "Developer or Admin") -> None:
    st.info(
        f"🔒 This action requires the **{required}** role. You are signed in as "
        f"**{current_role().upper()}**, so it is read-only for you."
    )


# ---------------------------------------------------------------------- sources
SOURCES_TTL_SECONDS = 4.0


def load_sources(client: Optional[CodeSenseAPIClient] = None, quiet: bool = True, force: bool = False) -> List[Dict[str, Any]]:
    """List sources, memoised for a few seconds so the sidebar and the active view share one call."""
    cache = st.session_state.get("_sources_cache")
    now = time.monotonic()
    if not force and cache and now - cache[0] < SOURCES_TTL_SECONDS:
        return cache[1]
    client = client or get_client()
    data = safe_call(client.list_sources, quiet=quiet)
    if data is None:
        return cache[1] if cache else []
    sources = data.get("sources", [])
    st.session_state["_sources_cache"] = (now, sources)
    return sources


def invalidate_sources() -> None:
    st.session_state.pop("_sources_cache", None)


def active_source_id() -> Optional[str]:
    return st.session_state.get("active_source_id")


def require_source(sources: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Return the active source dict, or render a hint and return None."""
    sid = active_source_id()
    match = next((s for s in sources if s.get("id") == sid), None)
    if match is None:
        st.info("👈 Ingest a source in **Sources Hub** and select it in the sidebar to continue.")
    return match
