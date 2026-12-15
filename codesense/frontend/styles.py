"""Dark glassmorphic theme + small HTML helpers (badges, pills, KPI cards, trace rows).

All helpers return HTML strings and escape user-provided text, so views can safely render them
with `st.markdown(..., unsafe_allow_html=True)`.
"""

from __future__ import annotations

import html
from typing import Any, Iterable, Optional

THEME_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

html, body, [class*="css"] { font-family: 'Plus Jakarta Sans', sans-serif; }
code, pre, .mono { font-family: 'JetBrains Mono', monospace !important; }

.stApp {
    background:
        radial-gradient(1200px 600px at 0% 0%, rgba(99,102,241,0.10), transparent 60%),
        radial-gradient(900px 500px at 100% 0%, rgba(6,182,212,0.08), transparent 60%),
        radial-gradient(circle at 10% 20%, #0d1322 0%, #030712 100%);
    color: #f3f4f6;
}
.block-container { padding-top: 2.2rem; }

section[data-testid="stSidebar"] {
    background-color: rgba(3, 7, 18, 0.78) !important;
    backdrop-filter: blur(16px);
    border-right: 1px solid rgba(255, 255, 255, 0.08);
}

/* Brand */
.brand-title {
    font-size: 2.1rem; font-weight: 800; letter-spacing: -0.04rem; display: inline-block;
    background: linear-gradient(135deg, #6366f1 0%, #a855f7 50%, #06b6d4 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.brand-sub { color: #94a3b8; font-size: 0.86rem; margin-top: -0.3rem; }

/* Glass cards */
.glass-card {
    background: rgba(255, 255, 255, 0.028);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 14px; padding: 1.1rem 1.2rem; margin-bottom: 1rem;
    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.35); backdrop-filter: blur(8px);
    transition: border-color 0.25s ease, transform 0.25s ease;
}
.glass-card:hover { border-color: rgba(99, 102, 241, 0.35); transform: translateY(-1px); }
.glass-card h4 { margin: 0 0 0.35rem 0; font-size: 1.02rem; }
.card-muted { color: #94a3b8; font-size: 0.82rem; }

/* KPI */
.kpi-card {
    background: linear-gradient(160deg, rgba(99,102,241,0.10), rgba(255,255,255,0.02));
    border: 1px solid rgba(255,255,255,0.08); border-radius: 14px; padding: 0.9rem 1rem;
    margin-bottom: 0.8rem;
}
.kpi-label { font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.06rem; color: #9ca3af; }
.kpi-value { font-size: 1.55rem; font-weight: 700; color: #ffffff; line-height: 1.25; }
.kpi-hint { font-size: 0.75rem; color: #64748b; }

/* Badges */
.cs-badge {
    display: inline-flex; align-items: center; gap: 0.3rem;
    border-radius: 9999px; padding: 0.16rem 0.66rem; margin: 0 0.35rem 0.35rem 0;
    font-size: 0.72rem; font-weight: 650; letter-spacing: 0.02rem; border: 1px solid;
    white-space: nowrap;
}
.cs-indigo  { background: rgba(99,102,241,0.14); color: #a5b4fc; border-color: rgba(99,102,241,0.35); }
.cs-emerald { background: rgba(16,185,129,0.14); color: #6ee7b7; border-color: rgba(16,185,129,0.38); }
.cs-amber   { background: rgba(245,158,11,0.14); color: #fcd34d; border-color: rgba(245,158,11,0.38); }
.cs-red     { background: rgba(239,68,68,0.15);  color: #fca5a5; border-color: rgba(239,68,68,0.40); }
.cs-cyan    { background: rgba(6,182,212,0.13);  color: #67e8f9; border-color: rgba(6,182,212,0.32); }
.cs-violet  { background: rgba(168,85,247,0.14); color: #d8b4fe; border-color: rgba(168,85,247,0.36); }
.cs-slate   { background: rgba(148,163,184,0.10); color: #cbd5e1; border-color: rgba(148,163,184,0.26); }

/* Trace */
.trace-row {
    font-size: 0.84rem; color: #cbd5e1; padding: 0.38rem 0.6rem; margin-bottom: 0.38rem;
    border-left: 2px solid #6366f1; background: rgba(99,102,241,0.06); border-radius: 0 8px 8px 0;
}
.trace-row b { color: #e0e7ff; }
.trace-step { color: #818cf8; font-weight: 700; margin-right: 0.4rem; text-transform: uppercase;
    font-size: 0.7rem; letter-spacing: 0.06rem; }

/* Citations */
.cite-ref { font-family: 'JetBrains Mono', monospace; color: #d8b4fe; font-size: 0.82rem; }

/* Circuit breaker cards */
.cb-card { border-radius: 12px; padding: 0.8rem 1rem; border: 1px solid; margin-bottom: 0.7rem; }
.cb-closed    { background: rgba(16,185,129,0.08); border-color: rgba(16,185,129,0.35); }
.cb-half_open { background: rgba(245,158,11,0.08); border-color: rgba(245,158,11,0.38); }
.cb-open      { background: rgba(239,68,68,0.09);  border-color: rgba(239,68,68,0.42); }
.cb-name { font-weight: 700; font-size: 0.95rem; }

/* Auth console */
.auth-hero { text-align: center; margin: 1.2rem 0 1.4rem 0; }
.auth-hero .brand-title { font-size: 2.8rem; }

/* Streamlit tweaks */
div[data-testid="stExpander"] details { border-radius: 12px; border-color: rgba(255,255,255,0.08); }
.stTabs [data-baseweb="tab-list"] { gap: 0.4rem; }
.stTabs [data-baseweb="tab"] {
    background: rgba(255,255,255,0.03); border-radius: 10px 10px 0 0; padding: 0.4rem 0.9rem;
}
</style>
"""

ROLE_COLORS = {"admin": "red", "developer": "indigo", "viewer": "cyan"}

JOB_STATUS_COLORS = {
    "QUEUED": "slate",
    "FETCHING": "cyan",
    "PARSING": "cyan",
    "INDEXING_VECTOR": "violet",
    "INDEXING_GRAPH": "violet",
    "COMPLETED": "emerald",
    "FAILED": "red",
}

SOURCE_STATUS_COLORS = {"ready": "emerald", "indexing": "violet", "pending": "slate", "failed": "red"}

CIRCUIT_COLORS = {"CLOSED": "emerald", "HALF_OPEN": "amber", "OPEN": "red"}


def esc(value: Any) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def badge(text: Any, color: str = "indigo", icon: str = "") -> str:
    color = color if color in {"indigo", "emerald", "amber", "red", "cyan", "violet", "slate"} else "slate"
    prefix = f"{esc(icon)} " if icon else ""
    return f"<span class='cs-badge cs-{color}'>{prefix}{esc(text)}</span>"


def badges(items: Iterable[str]) -> str:
    return "<div>" + "".join(items) + "</div>"


def role_badge(role: Optional[str]) -> str:
    role = (role or "viewer").lower()
    return badge(role.upper(), ROLE_COLORS.get(role, "slate"))


def job_status_badge(status: Optional[str]) -> str:
    status = (status or "QUEUED").upper()
    return badge(status, JOB_STATUS_COLORS.get(status, "slate"))


def source_status_badge(status: Optional[str]) -> str:
    status = (status or "pending").lower()
    return badge(status.upper(), SOURCE_STATUS_COLORS.get(status, "slate"))


def health_badge(status: Optional[str]) -> str:
    status = (status or "offline").lower()
    color = {"healthy": "emerald", "degraded": "amber"}.get(status, "red")
    return badge(f"● {status.upper()}", color)


def kpi_card(label: str, value: Any, hint: str = "") -> str:
    hint_html = f"<div class='kpi-hint'>{esc(hint)}</div>" if hint else ""
    return (
        f"<div class='kpi-card'><div class='kpi-label'>{esc(label)}</div>"
        f"<div class='kpi-value'>{esc(value)}</div>{hint_html}</div>"
    )


def trace_row(step: str, body_html: str) -> str:
    """`body_html` must already be escaped / built from helpers."""
    return f"<div class='trace-row'><span class='trace-step'>{esc(step)}</span>{body_html}</div>"


def circuit_card(provider: str, snap: dict) -> str:
    state = str(snap.get("state", "CLOSED")).upper()
    css = state.lower()
    fails = snap.get("failure_count", 0)
    threshold = snap.get("failure_threshold", "?")
    trips = snap.get("total_trips", 0)
    cooldown = snap.get("cooldown_remaining_seconds", 0)
    last_err = snap.get("last_error")
    extra = f"<div class='card-muted'>Cooldown: {esc(cooldown)}s</div>" if state == "OPEN" else ""
    err = f"<div class='card-muted'>Last error: {esc(str(last_err)[:120])}</div>" if last_err else ""
    return (
        f"<div class='cb-card cb-{css}'><div class='cb-name'>{esc(provider)}</div>"
        f"{badge(state, CIRCUIT_COLORS.get(state, 'slate'))}"
        f"<div class='card-muted'>Failures: {esc(fails)}/{esc(threshold)} · Trips: {esc(trips)}</div>"
        f"{extra}{err}</div>"
    )


# ---------------------------------------------------------------------- formatting
def fmt_pct(value: Any, digits: int = 1) -> str:
    try:
        return f"{float(value) * 100:.{digits}f}%"
    except (TypeError, ValueError):
        return "—"


def fmt_float(value: Any, digits: int = 2) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "—"


def fmt_ms(value: Any) -> str:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "—"
    return f"{v / 1000:.2f} s" if v >= 10_000 else f"{v:.0f} ms"


def fmt_usd(value: Any) -> str:
    try:
        return f"${float(value):.4f}"
    except (TypeError, ValueError):
        return "$0.0000"


def fmt_int(value: Any) -> str:
    try:
        return f"{int(value):,}"
    except (TypeError, ValueError):
        return "0"


def telemetry_badges(t: dict) -> str:
    """Badges shown under each assistant reply, from a `done` payload / QueryResponse."""
    if not t:
        return ""
    out = []
    if t.get("blocked"):
        out.append(badge("BLOCKED · prompt injection", "red", "⛔"))
    out.append(badge("CACHE HIT", "emerald", "⚡") if t.get("cache_hit") else badge("LIVE", "indigo", "●"))
    if t.get("grounding_score") is not None:
        g = float(t["grounding_score"])
        out.append(badge(f"Grounding {g:.2f}", "emerald" if g >= 0.7 else "amber" if g >= 0.4 else "red"))
    if t.get("citation_accuracy") is not None:
        out.append(badge(f"Citation Acc {fmt_pct(t['citation_accuracy'], 0)}", "violet"))
    if int(t.get("redaction_count") or 0) > 0:
        out.append(badge(f"REDACTED ({int(t['redaction_count'])})", "amber", "🛡"))
    if t.get("latency_ms") is not None:
        out.append(badge(f"Latency {fmt_ms(t['latency_ms'])}", "slate"))
    if t.get("provider"):
        out.append(badge(f"Provider {t['provider']}", "cyan"))
    if t.get("total_tokens"):
        out.append(badge(f"Tokens {fmt_int(t['total_tokens'])}", "slate"))
    if t.get("estimated_cost_usd") is not None:
        out.append(badge(f"Cost {fmt_usd(t['estimated_cost_usd'])}", "slate"))
    if t.get("strategy"):
        out.append(badge(f"{t['strategy']}", "indigo"))
    return badges(out)
