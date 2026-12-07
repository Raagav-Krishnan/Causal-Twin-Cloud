"""ShopSphere service-map figure. THEME-AGNOSTIC: pass the SAME Plotly layout kwargs / palette your existing charts use."""
import plotly.graph_objects as go

DEFAULT_COLORS = dict(healthy="#2e8b57", degraded="#d98a00", critical="#d6322b", neutral="#8892a6",
                      line="#9aa3b2", ring_root="#d98a00", ring_default="#111111")   # <- REPLACE with the site's palette tokens


def _status(v, warn, crit, c):
    return (c["critical"], "critical") if v >= crit else ((c["degraded"], "degraded") if v >= warn else (c["healthy"], "healthy"))


def service_map_figure(row, root=None, layout=None, colors=None, height=420):
    """row: pandas Series/dict with db_latency, api_latency, cpu, memory, packet_loss (values at the selected t0).
    root: node name to ring as likely root cause (e.g. "Database"). layout: dict of Plotly layout kwargs copied from the
    existing chart helper (fonts, paper/plot background, margins). Auth/Product/Inventory/Payment have no metrics of
    their own in the simulator, so their colour is INFERRED from the database they depend on (say so in the caption)."""
    c = {**DEFAULT_COLORS, **(colors or {})}
    db = _status(row["db_latency"], 150, 400, c); api = _status(row["api_latency"], 300, 1000, c)
    res = _status(max(row["cpu"], row["memory"]), 70, 90, c); net = _status(row["packet_loss"], 1, 5, c)
    nodes = {"Customers": (0, 0, (c["neutral"], ""), ""), "API Gateway": (1.2, 0, api, f'{row["api_latency"]:.0f} ms'),
             "Auth": (2.6, 1.5, db, "inferred"), "Product": (2.6, 0.5, db, "inferred"),
             "Inventory": (2.6, -0.5, db, "inferred"), "Payment": (2.6, -1.5, db, "inferred"),
             "Database": (4.0, 0, db, f'{row["db_latency"]:.0f} ms'),
             "Compute": (1.2, -2.4, res, f'CPU {row["cpu"]:.0f}% / Mem {row["memory"]:.0f}%'),
             "Network": (0, -2.4, net, f'loss {row["packet_loss"]:.1f}%')}
    edges = [("Customers", "API Gateway"), ("API Gateway", "Auth"), ("API Gateway", "Product"), ("API Gateway", "Inventory"),
             ("API Gateway", "Payment"), ("Auth", "Database"), ("Product", "Database"), ("Inventory", "Database"),
             ("Payment", "Database"), ("Compute", "API Gateway"), ("Network", "Customers")]
    fig = go.Figure()
    for a, b in edges:
        fig.add_trace(go.Scatter(x=[nodes[a][0], nodes[b][0]], y=[nodes[a][1], nodes[b][1]], mode="lines",
                                 line=dict(color=c["line"], width=2), hoverinfo="skip", showlegend=False))
    for n, (x, y, (col, st_), val) in nodes.items():
        is_root = n == root
        fig.add_trace(go.Scatter(x=[x], y=[y], mode="markers+text", text=[f"<b>{n}</b><br>{val}"], textposition="bottom center",
                                 marker=dict(size=34, color=col, line=dict(color=c["ring_root"] if is_root else c["ring_default"], width=5 if is_root else 1)),
                                 hovertext=f"{n}: {st_}", showlegend=False))
    fig.update_layout(height=height, xaxis=dict(visible=False, range=[-0.6, 4.6]), yaxis=dict(visible=False, range=[-3.4, 2.2]),
                      **(layout or {}))
    return fig
