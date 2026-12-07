"""Plotly chart builders for the CausalTwin Cloud control panel.

Function names, arguments and returned objects are unchanged – only the visual
styling has been refined to match the enterprise control-panel theme.
"""
import math

import numpy as np
import networkx as nx
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from config import NICE

# ---------------------------------------------------------------- theme
FONT = "Inter, 'Segoe UI', system-ui, -apple-system, sans-serif"
MONO = "'JetBrains Mono', 'SFMono-Regular', Consolas, monospace"
PANEL_BG = "rgba(0,0,0,0)"
GRID = "#cccccc"
AXIS = "#9a9a9a"
TEXT = "#1a1a1a"
MUTED = "#5a5a5a"
FAINT = "#636363"
ACCENT = "#1a1a1a"
GOOD = "#1a1a1a"
WARN = "#a86a12"
BAD = "#fd3736"

VALUE_COLORS = {
    "request_rate": "#1f1f1f",
    "packet_loss": "#6b6b6b",
    "db_latency": "#fd3736",
    "api_latency": "#2f2f2f",
    "queue": "#9a9a9a",
    "cpu": "#4a4a4a",
    "memory": "#7a7a7a",
    "error_rate": "#fd3736",
    "availability": "#1a1a1a",
    "risk": "#a86a12",
}

DARK = dict(
    paper_bgcolor=PANEL_BG,
    plot_bgcolor=PANEL_BG,
    margin=dict(l=10, r=14, t=40, b=10),
)

STATUS_COLOR = {
    "simulator-known": "#8a8a8a",
    "discovered + simulator-known": "#1a1a1a",
    "discovered hypothesis (not in ground truth)": "#fd3736",
}


def _grid_shape(n: int):
    """Rows/cols for a compact, responsive chart grid."""
    if n <= 3:
        return n, 1
    cols = 2 if n > 4 else 1
    rows = math.ceil(n / cols)
    return rows, cols


def _base_layout(height: int, title: str | None = None, legend: bool = False) -> dict:
    layout = dict(
        height=height,
        paper_bgcolor=PANEL_BG,
        plot_bgcolor=PANEL_BG,
        margin=dict(l=14, r=16, t=46 if title else 30, b=18),
        font=dict(family=FONT, size=11, color=TEXT),
        hoverlabel=dict(
            bgcolor="#1a1a1a", bordercolor="#1a1a1a", font=dict(family=FONT, size=11, color="#ffffff")
        ),
        showlegend=legend,
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
            bgcolor="rgba(0,0,0,0)", font=dict(size=10, color=MUTED),
        ),
    )
    if title:
        layout["title"] = dict(
            text=title,
            x=0.01,
            y=0.985,
            xanchor="left",
            yanchor="top",
            font=dict(family=FONT, size=11, color=MUTED),
        )
    return layout


def _style_axes(fig, rows: int, cols: int, total: int, show_x_titles: bool = False):
    fig.update_xaxes(
        showgrid=False,
        zeroline=False,
        showline=True,
        linecolor=AXIS,
        linewidth=1,
        tickfont=dict(family=MONO, size=9, color=FAINT),
        ticks="outside",
        tickcolor=AXIS,
        ticklen=3,
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor=GRID,
        gridwidth=1,
        zeroline=False,
        showline=False,
        tickfont=dict(family=MONO, size=9, color=FAINT),
    )
    # hide axes for unused grid cells
    for idx in range(total, rows * cols):
        r, c = idx // cols + 1, idx % cols + 1
        fig.update_xaxes(visible=False, row=r, col=c)
        fig.update_yaxes(visible=False, row=r, col=c)


def _style_subplot_titles(fig):
    for ann in fig.layout.annotations:
        ann.font = dict(family=FONT, size=10.5, color=MUTED)


# ---------------------------------------------------------------- telemetry
def timeseries(df, cols, title, t_mark=None, height=520):
    n = len(cols)
    rows, cols_n = _grid_shape(n)
    total = rows * cols_n
    titles = [NICE.get(c, c) for c in cols] + [""] * (total - n)

    fig = make_subplots(
        rows=rows,
        cols=cols_n,
        shared_xaxes=False,
        vertical_spacing=0.12 if rows > 1 else 0.04,
        horizontal_spacing=0.07,
        subplot_titles=titles,
    )

    for i, c in enumerate(cols):
        r, col = i // cols_n + 1, i % cols_n + 1
        color = VALUE_COLORS.get(c, ACCENT)
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df[c],
                name=NICE.get(c, c),
                mode="lines",
                line=dict(color=color, width=1.9, shape="spline", smoothing=0.55),
                hovertemplate=f"<b>{NICE.get(c, c)}</b><br>t=%{{x}}<br>%{{y:.2f}}<extra></extra>",
            ),
            row=r,
            col=col,
        )
        if t_mark is not None:
            fig.add_vline(
                x=t_mark,
                line_dash="dot",
                line_color=WARN,
                line_width=1.2,
                opacity=0.7,
                row=r,
                col=col,
            )

    fig.update_layout(**{**_base_layout(height, title=title), "hovermode": "x unified"})
    _style_axes(fig, rows, cols_n, n)
    _style_subplot_titles(fig)
    return fig


# ---------------------------------------------------------------- counterfactual
def compare_chart(base, cf, cols, t0):
    n = len(cols)
    rows, cols_n = _grid_shape(n)
    total = rows * cols_n
    titles = [NICE.get(c, c) for c in cols] + [""] * (total - n)

    fig = make_subplots(
        rows=rows,
        cols=cols_n,
        shared_xaxes=False,
        vertical_spacing=0.13 if rows > 1 else 0.04,
        horizontal_spacing=0.07,
        subplot_titles=titles,
    )

    for i, c in enumerate(cols):
        r, col = i // cols_n + 1, i % cols_n + 1
        fig.add_trace(
            go.Scatter(
                x=base.index,
                y=base[c],
                name="Baseline (no action)",
                mode="lines",
                line=dict(color=BAD, width=1.7, dash="solid"),
                legendgroup="baseline",
                showlegend=i == 0,
                hovertemplate=f"<b>Baseline · {NICE.get(c, c)}</b><br>t=%{{x}}<br>%{{y:.2f}}<extra></extra>",
            ),
            row=r,
            col=col,
        )
        fig.add_trace(
            go.Scatter(
                x=cf.index,
                y=cf[c],
                name="do(intervention) — SIMULATED",
                mode="lines",
                line=dict(color=GOOD, width=1.9, dash="dash"),
                legendgroup="counterfactual",
                showlegend=i == 0,
                hovertemplate=f"<b>do() · {NICE.get(c, c)}</b><br>t=%{{x}}<br>%{{y:.2f}}<extra></extra>",
            ),
            row=r,
            col=col,
        )
        fig.add_vline(
            x=t0,
            line_dash="dot",
            line_color=WARN,
            line_width=1.2,
            opacity=0.7,
            row=r,
            col=col,
        )

    fig.update_layout(**{**_base_layout(640, legend=True), "hovermode": "x unified"})
    _style_axes(fig, rows, cols_n, n)
    _style_subplot_titles(fig)
    return fig


# ---------------------------------------------------------------- causal graph
def causal_graph(G, highlight=None):
    layers = {
        "request_rate": 0,
        "packet_loss": 0,
        "db_latency": 1,
        "api_latency": 2,
        "queue": 3,
        "cpu": 4,
        "memory": 4,
        "error_rate": 5,
        "availability": 6,
    }
    ys = {
        "request_rate": 1,
        "packet_loss": -1,
        "db_latency": 0,
        "api_latency": 0,
        "queue": 0,
        "cpu": 0.8,
        "memory": -0.8,
        "error_rate": 0,
        "availability": 0,
    }
    pos = {n: (layers.get(n, 3), ys.get(n, 0)) for n in G.nodes}
    hl = set(zip(highlight, highlight[1:])) if highlight else set()
    hl_nodes = set(highlight) if highlight else set()

    fig = go.Figure()

    for u, v, d in G.edges(data=True):
        (x0, y0), (x1, y1) = pos[u], pos[v]
        on_path = (u, v) in hl
        width = 3.0 if on_path else 1.4
        color = BAD if on_path else STATUS_COLOR.get(d["status"], "#8a8a8a")
        opacity = 1.0 if on_path else 0.72
        fig.add_trace(
            go.Scatter(
                x=[x0, x1],
                y=[y0, y1],
                mode="lines",
                line=dict(color=color, width=width),
                opacity=opacity,
                hoverinfo="text",
                text=f"{NICE[u]} → {NICE[v]} (lag {d['lag']})<br>{d['status']}",
                showlegend=False,
            )
        )
        fig.add_annotation(
            x=x1,
            y=y1,
            ax=x0,
            ay=y0,
            xref="x",
            yref="y",
            axref="x",
            ayref="y",
            showarrow=True,
            arrowhead=3,
            arrowsize=1.05,
            arrowwidth=1,
            arrowcolor=color,
            standoff=20,
            startstandoff=20,
            opacity=opacity,
        )

    node_names = list(G.nodes)
    node_x = [pos[n][0] for n in node_names]
    node_y = [pos[n][1] for n in node_names]
    node_colors = [BAD if n in hl_nodes else "#1a1a1a" for n in node_names]
    node_sizes = [30 if n in hl_nodes else 24 for n in node_names]

    # Labels on the long horizontal spine would collide at narrow widths.
    # Stagger every other spine label above/below so neighbouring nodes stay legible.
    spine = sorted([n for n in node_names if abs(pos[n][1]) < 1e-9], key=lambda n: pos[n][0])
    below = {n for i, n in enumerate(spine) if i % 2 == 1}
    top_nodes = [n for n in node_names if n not in below]
    bottom_nodes = [n for n in spine if n in below]

    fig.add_trace(
        go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers",
            customdata=[NICE[n] for n in node_names],
            marker=dict(
                size=node_sizes,
                color=node_colors,
                line=dict(color="#ffffff", width=1.2),
                opacity=0.97,
            ),
            hovertemplate="<b>%{customdata}</b><extra></extra>",
            showlegend=False,
        )
    )
    for group, position in ((top_nodes, "top center"), (bottom_nodes, "bottom center")):
        if not group:
            continue
        fig.add_trace(
            go.Scatter(
                x=[pos[n][0] for n in group],
                y=[pos[n][1] for n in group],
                mode="text",
                text=[NICE[n] for n in group],
                textposition=position,
                textfont=dict(family=FONT, size=10.5, color=TEXT),
                hoverinfo="skip",
                showlegend=False,
            )
        )

    for k, c in STATUS_COLOR.items():
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="lines",
                line=dict(color=c, width=2.4),
                name=k,
            )
        )

    fig.update_layout(
        xaxis=dict(visible=False),
        yaxis=dict(visible=False, range=[-1.75, 1.95]),
        **{
            **_base_layout(470, legend=True),
            "margin": dict(l=10, r=10, t=30, b=42),
        },
    )
    return fig
