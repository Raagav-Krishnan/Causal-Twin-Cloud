import numpy as np, networkx as nx, plotly.graph_objects as go
from plotly.subplots import make_subplots
from config import NICE

DARK = dict(template="plotly_dark", paper_bgcolor="#0e1420", plot_bgcolor="#0e1420", margin=dict(l=10, r=10, t=40, b=10))
STATUS_COLOR = {"simulator-known": "#8892a6", "discovered + simulator-known": "#2ecc71",
                "discovered hypothesis (not in ground truth)": "#e74c3c"}


def timeseries(df, cols, title, t_mark=None, height=420):
    fig = make_subplots(rows=len(cols), cols=1, shared_xaxes=True, vertical_spacing=0.03, subplot_titles=[NICE.get(c, c) for c in cols])
    for i, c in enumerate(cols, 1):
        fig.add_trace(go.Scatter(x=df.index, y=df[c], name=NICE.get(c, c), line=dict(width=2)), row=i, col=1)
        if t_mark is not None:
            fig.add_vline(x=t_mark, line_dash="dot", line_color="#f39c12", row=i, col=1)
    fig.update_layout(title=title, showlegend=False, height=height, **DARK)
    return fig


def compare_chart(base, cf, cols, t0):
    fig = make_subplots(rows=len(cols), cols=1, shared_xaxes=True, vertical_spacing=0.04, subplot_titles=[NICE.get(c, c) for c in cols])
    for i, c in enumerate(cols, 1):
        fig.add_trace(go.Scatter(x=base.index, y=base[c], name="Baseline (no action)", line=dict(color="#e74c3c", width=2), showlegend=i == 1), row=i, col=1)
        fig.add_trace(go.Scatter(x=cf.index, y=cf[c], name="do(intervention) — SIMULATED", line=dict(color="#2ecc71", width=2, dash="dash"), showlegend=i == 1), row=i, col=1)
        fig.add_vline(x=t0, line_dash="dot", line_color="#f39c12", row=i, col=1)
    fig.update_layout(height=170 * len(cols) + 60, **DARK)
    return fig


def causal_graph(G, highlight=None):
    layers = {"request_rate": 0, "packet_loss": 0, "db_latency": 1, "api_latency": 2, "queue": 3, "cpu": 4, "memory": 4,
              "error_rate": 5, "availability": 6}
    ys = {"request_rate": 1, "packet_loss": -1, "db_latency": 0, "api_latency": 0, "queue": 0, "cpu": 0.8, "memory": -0.8,
          "error_rate": 0, "availability": 0}
    pos = {n: (layers.get(n, 3), ys.get(n, 0)) for n in G.nodes}
    fig = go.Figure()
    hl = set(zip(highlight, highlight[1:])) if highlight else set()
    for u, v, d in G.edges(data=True):
        (x0, y0), (x1, y1) = pos[u], pos[v]
        w = 5 if (u, v) in hl else 2
        col = "#f39c12" if (u, v) in hl else STATUS_COLOR.get(d["status"], "#8892a6")
        fig.add_trace(go.Scatter(x=[x0, x1], y=[y0, y1], mode="lines", line=dict(color=col, width=w), hoverinfo="text",
                                 text=f"{NICE[u]} → {NICE[v]} (lag {d['lag']})<br>{d['status']}", showlegend=False))
        fig.add_annotation(x=x1, y=y1, ax=x0, ay=y0, xref="x", yref="y", axref="x", ayref="y", showarrow=True,
                           arrowhead=3, arrowsize=1.2, arrowwidth=1, arrowcolor=col, standoff=18, startstandoff=18)
    fig.add_trace(go.Scatter(x=[pos[n][0] for n in G.nodes], y=[pos[n][1] for n in G.nodes], mode="markers+text",
                             text=[NICE[n] for n in G.nodes], textposition="top center",
                             marker=dict(size=26, color="#1f6feb", line=dict(color="white", width=1)), showlegend=False))
    for k, c in STATUS_COLOR.items():
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", line=dict(color=c, width=3), name=k))
    fig.update_layout(height=430, xaxis=dict(visible=False), yaxis=dict(visible=False, range=[-1.6, 1.8]), legend=dict(orientation="h", y=-0.05), **DARK)
    return fig
