"""Warm parchment & obsidian ledger theme + safe HTML component helpers.

CSS tokens and rules live in `theme.css` (stamped & linted by Hallmark).
All helpers return escaped HTML strings for safe rendering via `st.markdown(..., unsafe_allow_html=True)`.
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any, Iterable, Optional

_THEME_FILE = Path(__file__).resolve().parent / "theme.css"
THEME_CSS = f"<style>\n{_THEME_FILE.read_text(encoding='utf-8')}\n</style>"

# Minimal geometric monogram (22x22) — avoids emojis as brand icons
BRAND_MARK_SVG = (
    "<span class='brand-mark' aria-hidden='true'>"
    "<svg width='18' height='18' viewBox='0 0 24 24' fill='none' stroke='currentColor' "
    "stroke-width='2' stroke-linecap='round' stroke-linejoin='round'>"
    "<path d='M8 6L3 12l5 6'/><path d='M16 6l5 6-5 6'/><path d='M14 4l-4 16'/>"
    "</svg></span>"
)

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
    return "<div class='cs-badge-row'>" + "".join(items) + "</div>"


def role_badge(role: Optional[str]) -> str:
    role_key = (role or "viewer").lower()
    return badge(role_key.capitalize(), ROLE_COLORS.get(role_key, "slate"))


def job_status_badge(status: Optional[str]) -> str:
    status_key = (status or "QUEUED").upper()
    label = status_key.replace("_", " ").capitalize()
    return badge(label, JOB_STATUS_COLORS.get(status_key, "slate"))


def source_status_badge(status: Optional[str]) -> str:
    status_key = (status or "pending").lower()
    return badge(status_key.capitalize(), SOURCE_STATUS_COLORS.get(status_key, "slate"))


def health_badge(status: Optional[str]) -> str:
    status_key = (status or "offline").lower()
    color = {"healthy": "emerald", "degraded": "amber"}.get(status_key, "red")
    return badge(f"Status: {status_key.capitalize()}", color)


def section_header(title: str, subtitle: str = "") -> str:
    sub_html = f"<p class='section-desc'>{esc(subtitle)}</p>" if subtitle else ""
    return f"<div class='section-header'><h2 class='section-heading'>{esc(title)}</h2>{sub_html}</div>"


def kpi_card(label: str, value: Any, hint: str = "") -> str:
    hint_html = f"<div class='kpi-hint'>{esc(hint)}</div>" if hint else ""
    return (
        f"<div class='kpi-card'><div class='kpi-label'>{esc(label)}</div>"
        f"<div class='kpi-value'>{esc(value)}</div>{hint_html}</div>"
    )


def kpi_band(items: Iterable[tuple], featured_index: int = 0) -> str:
    """Render a dark obsidian horizontal telemetry strip with warm terracotta lead figure."""
    cells = []
    for idx, item in enumerate(items):
        label, value = item[0], item[1]
        hint = item[2] if len(item) > 2 else ""
        cls = "kpi-band-cell is-featured" if idx == featured_index else "kpi-band-cell"
        hint_html = f"<div class='kpi-band-hint'>{esc(hint)}</div>" if hint else ""
        cells.append(
            f"<div class='{cls}'>"
            f"<div class='kpi-band-label'>{esc(label)}</div>"
            f"<div class='kpi-band-value'>{esc(value)}</div>"
            f"{hint_html}</div>"
        )
    return f"<div class='kpi-band'>{''.join(cells)}</div>"


def trace_row(step: str, body_html: str) -> str:
    """`body_html` must already be escaped / built from helpers."""
    return f"<div class='trace-row'><span class='trace-step'>{esc(step)}</span>{body_html}</div>"


def circuit_card(provider: str, snap: dict) -> str:
    state = str(snap.get("state", "CLOSED")).upper()
    css = state.lower()
    state_label = state.replace("_", " ").capitalize()
    fails = snap.get("failure_count", 0)
    threshold = snap.get("failure_threshold", "?")
    trips = snap.get("total_trips", 0)
    cooldown = snap.get("cooldown_remaining_seconds", 0)
    last_err = snap.get("last_error")
    extra = f"<div class='card-muted'>Cooldown remaining: {esc(cooldown)}s</div>" if state == "OPEN" else ""
    err = f"<div class='card-muted'>Last error: {esc(str(last_err)[:120])}</div>" if last_err else ""
    return (
        f"<div class='cb-card cb-{css}'>"
        f"<div class='cb-head'><span class='cb-name'>{esc(provider)}</span>"
        f"{badge(state_label, CIRCUIT_COLORS.get(state, 'slate'))}</div>"
        f"<div class='card-muted'>Failures: {esc(fails)}/{esc(threshold)} &nbsp; Trips: {esc(trips)}</div>"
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
        out.append(badge("BLOCKED — prompt injection", "red"))
    out.append(badge("CACHE HIT", "emerald") if t.get("cache_hit") else badge("Live response", "indigo"))
    if t.get("grounding_score") is not None:
        g = float(t["grounding_score"])
        out.append(badge(f"Grounding {g:.2f}", "emerald" if g >= 0.7 else "amber" if g >= 0.4 else "red"))
    if t.get("citation_accuracy") is not None:
        out.append(badge(f"Citation accuracy {fmt_pct(t['citation_accuracy'], 0)}", "violet"))
    if int(t.get("redaction_count") or 0) > 0:
        out.append(badge(f"REDACTED ({int(t['redaction_count'])})", "amber"))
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
