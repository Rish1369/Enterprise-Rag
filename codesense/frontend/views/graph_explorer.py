"""Knowledge graph explorer: Plotly network view, node search, neighborhoods, callers/dependents."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence

import networkx as nx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from styles import badge, badges, esc, fmt_int
from views.common import get_client, load_sources, require_source, safe_call

NODE_TYPES = ["Source", "File", "Module", "Class", "Function", "DocSection"]
NODE_COLORS = {
    "Source": "#f472b6",
    "File": "#60a5fa",
    "Module": "#22d3ee",
    "Class": "#a855f7",
    "Function": "#34d399",
    "DocSection": "#fbbf24",
}
EDGE_COLORS = {
    "CONTAINS": "rgba(148,163,184,0.35)",
    "IMPORTS": "rgba(34,211,238,0.55)",
    "CALLS": "rgba(52,211,153,0.6)",
}
_DEFAULT_EDGE_COLOR = "rgba(168,85,247,0.45)"


# ---------------------------------------------------------------------- pure figure builder
def _hover(node: Dict[str, Any], degree: int) -> str:
    props = node.get("properties") or {}
    lines = [f"<b>{esc(node.get('name') or node.get('id'))}</b>", f"type: {esc(node.get('type'))}", f"id: {esc(node.get('id'))}"]
    if node.get("file_path"):
        loc = esc(node["file_path"])
        if node.get("start_line"):
            loc += f":{node['start_line']}-{node.get('end_line') or node['start_line']}"
        lines.append(f"file: {loc}")
    if props.get("qualname"):
        lines.append(f"qualname: {esc(props['qualname'])}")
    if node.get("hop") is not None:
        lines.append(f"hop: {node['hop']}")
    lines.append(f"degree: {degree}")
    return "<br>".join(lines)


def compute_layout(graph: nx.Graph, algorithm: str = "spring", seed: int = 42) -> Dict[str, Sequence[float]]:
    n = graph.number_of_nodes()
    if n == 0:
        return {}
    if n == 1:
        return {next(iter(graph.nodes)): (0.0, 0.0)}
    if algorithm == "kamada_kawai":
        try:
            return nx.kamada_kawai_layout(graph)
        except Exception:  # scipy missing or disconnected edge cases → fall back
            pass
    k = 1.6 / (n ** 0.5)
    return nx.spring_layout(graph, seed=seed, k=k, iterations=60)


def build_plotly_graph_figure(
    nodes: Iterable[Dict[str, Any]],
    edges: Iterable[Dict[str, Any]],
    node_types: Optional[Sequence[str]] = None,
    highlight_ids: Optional[Iterable[str]] = None,
    center_id: Optional[str] = None,
    layout: str = "spring",
    height: int = 620,
) -> go.Figure:
    """Build a Plotly network figure from backend graph nodes/edges.

    * `node_types` keeps only those types (edges to dropped nodes are removed).
    * `highlight_ids` are drawn larger with a bright outline; `center_id` gets a star marker.
    * Each node trace carries the node id in `customdata` so chart selections map back to ids.
    """
    allowed = set(node_types) if node_types else None
    node_list = [n for n in nodes if n.get("id") and (allowed is None or n.get("type") in allowed)]
    node_ids = {n["id"] for n in node_list}
    edge_list = [e for e in edges if e.get("source") in node_ids and e.get("target") in node_ids]
    highlight = set(highlight_ids or [])

    fig = go.Figure()
    fig.update_layout(
        height=height,
        showlegend=True,
        hovermode="closest",
        margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e5e7eb"),
        legend=dict(bgcolor="rgba(3,7,18,0.6)", bordercolor="rgba(255,255,255,0.1)", borderwidth=1),
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        dragmode="pan",
    )
    if not node_list:
        fig.add_annotation(
            text="No graph nodes to display",
            x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False,
            font=dict(size=16, color="#94a3b8"),
        )
        return fig

    g = nx.Graph()
    g.add_nodes_from(node_ids)
    g.add_edges_from((e["source"], e["target"]) for e in edge_list)
    pos = compute_layout(g, layout)
    degree = dict(g.degree())

    # Edges: one trace per edge type for a readable legend
    by_type: Dict[str, List[Dict[str, Any]]] = {}
    for e in edge_list:
        by_type.setdefault(str(e.get("type", "EDGE")), []).append(e)
    for etype, items in sorted(by_type.items()):
        xs: List[Optional[float]] = []
        ys: List[Optional[float]] = []
        for e in items:
            x0, y0 = pos[e["source"]]
            x1, y1 = pos[e["target"]]
            xs += [x0, x1, None]
            ys += [y0, y1, None]
        fig.add_trace(
            go.Scatter(
                x=xs, y=ys, mode="lines", hoverinfo="skip", name=f"{etype} ({len(items)})",
                line=dict(width=1.2 if etype != "CONTAINS" else 0.8, color=EDGE_COLORS.get(etype, _DEFAULT_EDGE_COLOR)),
                legendgroup="edges",
            )
        )

    # Nodes: one trace per node type (color-coded legend)
    present = [t for t in NODE_TYPES if any(n.get("type") == t for n in node_list)]
    present += sorted({str(n.get("type")) for n in node_list} - set(NODE_TYPES))
    for ntype in present:
        items = [n for n in node_list if n.get("type") == ntype]
        sizes, line_w, line_c, symbols = [], [], [], []
        for n in items:
            d = degree.get(n["id"], 0)
            base = 9 + min(d, 25) * 0.9
            is_hi = n["id"] in highlight or n["id"] == center_id
            sizes.append(base * (1.6 if n["id"] == center_id else 1.3 if is_hi else 1.0))
            line_w.append(3 if is_hi else 0.6)
            line_c.append("#ffffff" if is_hi else "rgba(3,7,18,0.9)")
            symbols.append("star" if n["id"] == center_id else "circle")
        show_labels = len(node_list) <= 60
        fig.add_trace(
            go.Scatter(
                x=[pos[n["id"]][0] for n in items],
                y=[pos[n["id"]][1] for n in items],
                mode="markers+text" if show_labels else "markers",
                text=[str(n.get("name") or "")[:24] for n in items] if show_labels else None,
                textposition="top center",
                textfont=dict(size=9, color="#cbd5e1"),
                name=f"{ntype} ({len(items)})",
                customdata=[n["id"] for n in items],
                hovertext=[_hover(n, degree.get(n["id"], 0)) for n in items],
                hoverinfo="text",
                marker=dict(
                    size=sizes,
                    color=NODE_COLORS.get(ntype, "#94a3b8"),
                    symbol=symbols,
                    line=dict(width=line_w, color=line_c),
                    opacity=0.95,
                ),
            )
        )
    return fig


def selected_node_id(event: Any) -> Optional[str]:
    """Extract the clicked node id from a `st.plotly_chart(on_select=...)` event."""
    try:
        points = event.selection.points if hasattr(event, "selection") else event["selection"]["points"]
    except (KeyError, TypeError, AttributeError):
        return None
    for p in points or []:
        cd = p.get("customdata") if isinstance(p, dict) else None
        if isinstance(cd, list):
            cd = cd[0] if cd else None
        if cd:
            return str(cd)
    return None


def trace_results_frame(results: List[Dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Name": r.get("name"),
                "Type": r.get("type"),
                "Depth": r.get("depth"),
                "File": r.get("file_path"),
                "Lines": ", ".join(str(x) for x in (r.get("lines") or [])) or (
                    f"{r.get('start_line')}-{r.get('end_line')}" if r.get("start_line") else ""
                ),
                "Via": r.get("via"),
                "Node ID": r.get("id"),
            }
            for r in results
        ]
    )


# ---------------------------------------------------------------------- UI panels
def _neighborhood_panel(source_id: str) -> None:
    focus = st.session_state.get("graph_focus")
    st.markdown("#### 🎯 Node search & neighborhood focus")
    client = get_client()
    c1, c2 = st.columns([3, 1])
    q = c1.text_input("Search nodes (name, qualname, path, module)", key="kg_search_q", placeholder="format_name")
    types = c2.multiselect("Types", NODE_TYPES, key="kg_search_types")
    if q.strip():
        found = (safe_call(client.search_graph, source_id, q.strip(), types or None, 25, context="Graph search") or {}).get("nodes", [])
        if found:
            labels = [f"{n['type']} · {n.get('name')} · {n.get('file_path') or ''}" for n in found]
            pick = st.selectbox("Matches", labels, key="kg_search_pick")
            if st.button("Focus on this node", key="kg_focus_btn"):
                st.session_state["graph_focus"] = found[labels.index(pick)]["id"]
                st.rerun()
        else:
            st.caption("No matching nodes.")

    if not focus:
        st.caption("Tip: click a node in the graph above, or search, to explore its 1–2 hop neighborhood.")
        return
    c1, c2, c3 = st.columns([2, 1, 1])
    c1.markdown(f"Focused node: <span class='mono cite-ref'>{esc(focus)}</span>", unsafe_allow_html=True)
    hops = c2.radio("Hops", [1, 2], horizontal=True, key="kg_hops")
    direction = c3.selectbox("Direction", ["both", "out", "in"], key="kg_dir")
    hood = safe_call(client.graph_neighbors, source_id, focus, hops, direction, context="Neighborhood")
    if not hood:
        return
    center = hood.get("center") or {}
    nodes = [center] + [n for n in hood.get("nodes", []) if n.get("id") != center.get("id")]
    st.markdown(
        badges([badge(f"{len(nodes)} nodes", "indigo"), badge(f"{len(hood.get('edges', []))} edges", "slate"),
                badge(center.get("type", ""), "violet")]),
        unsafe_allow_html=True,
    )
    fig = build_plotly_graph_figure(nodes, hood.get("edges", []), center_id=center.get("id"), height=460)
    st.plotly_chart(fig, width="stretch", key="kg_hood_chart", config={"displaylogo": False})
    if st.button("Clear focus", key="kg_clear_focus"):
        st.session_state.pop("graph_focus", None)
        st.rerun()


def _dependency_tools(source_id: str) -> None:
    st.markdown("#### 🔗 GraphRAG dependency tracing")
    client = get_client()
    c1, c2 = st.columns(2, gap="large")
    with c1:
        with st.container(border=True):
            st.markdown("**What calls X?**")
            with st.form("callers_form"):
                sym = st.text_input("Symbol (name, qualname or node id)", placeholder="format_name")
                depth = st.slider("Depth", 1, 3, 1, key="callers_depth")
                go_btn = st.form_submit_button("Trace callers", width="stretch")
            if go_btn and sym.strip():
                res = safe_call(client.graph_callers, source_id, sym.strip(), depth, context="Callers")
                if res is not None:
                    _render_trace_result(res, "caller")
    with c2:
        with st.container(border=True):
            st.markdown("**What depends on module Y?**")
            with st.form("dependents_form"):
                mod = st.text_input("Module (path, dotted name, package or node id)", placeholder="pkg/utils.py")
                depth = st.slider("Depth", 1, 3, 1, key="deps_depth")
                go_btn = st.form_submit_button("Trace dependents", width="stretch")
            if go_btn and mod.strip():
                res = safe_call(client.graph_dependents, source_id, mod.strip(), depth, context="Dependents")
                if res is not None:
                    _render_trace_result(res, "dependent")


def _render_trace_result(res: Dict[str, Any], noun: str) -> None:
    targets = res.get("targets", [])
    results = res.get("results", [])
    if not targets:
        st.info(f"No graph node matched `{res.get('query')}`.")
        return
    st.caption("Resolved to: " + ", ".join(f"`{t.get('id')}`" for t in targets[:5]))
    if not results:
        st.success(f"No {noun}s found — nothing in this source references it.")
        return
    st.markdown(f"**{len(results)} {noun}(s)**")
    st.dataframe(trace_results_frame(results), hide_index=True, width="stretch")


# ---------------------------------------------------------------------- entry
def render() -> None:
    sources = load_sources()
    st.markdown("### 🕸️ Knowledge Graph Explorer")
    source = require_source(sources)
    if source is None:
        return
    sid = source["id"]
    client = get_client()

    c1, c2, c3 = st.columns([3, 1.4, 1])
    types = c1.multiselect("Node types", NODE_TYPES, default=["File", "Module", "Class", "Function"], key="kg_types")
    limit = c2.slider("Node limit", 25, 300, 120, step=25, key="kg_limit")
    layout = c3.selectbox("Layout", ["spring", "kamada_kawai"], key="kg_layout")

    data = safe_call(client.get_graph, sid, limit, types or None, context="Graph export")
    if data is None:
        return
    st.markdown(
        badges(
            [
                badge(f"{fmt_int(len(data.get('nodes', [])))} / {fmt_int(data.get('total_nodes'))} nodes", "indigo"),
                badge(f"{fmt_int(len(data.get('edges', [])))} / {fmt_int(data.get('total_edges'))} edges", "slate"),
            ]
            + ([badge("TRUNCATED · most-connected nodes shown", "amber")] if data.get("truncated") else [])
        ),
        unsafe_allow_html=True,
    )
    fig = build_plotly_graph_figure(
        data.get("nodes", []),
        data.get("edges", []),
        node_types=types or None,
        highlight_ids=[st.session_state["graph_focus"]] if st.session_state.get("graph_focus") else None,
        layout=layout,
    )
    event = st.plotly_chart(
        fig,
        width="stretch",
        key=f"kg_chart_{sid}",
        on_select="rerun",
        selection_mode="points",
        config={"displaylogo": False, "scrollZoom": True},
    )
    clicked = selected_node_id(event)
    # The chart keeps its selection across reruns: only react to a *new* click.
    if clicked and clicked != st.session_state.get("_kg_last_click"):
        st.session_state["_kg_last_click"] = clicked
        st.session_state["graph_focus"] = clicked
        st.rerun()

    st.divider()
    _neighborhood_panel(sid)
    st.divider()
    _dependency_tools(sid)
