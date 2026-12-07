"""Presentation-only payload builder for the Neo-Brutalist causal graph.

This module computes NOTHING causal: it reads the graph, propagation path,
candidate roots and the current telemetry row that the backend already
produced, and packages them (plus layout positions and honest per-node
metric status) for the ``components/causal_graph`` frontend and for the
explanation panel / AI facts in ``app.py``.

Edges, relationships and node values are passed through unchanged. Metric
status thresholds mirror the ones already used by the overview KPI cards,
the service map and the AI warning thresholds in ``app.py``.
"""
from __future__ import annotations

import networkx as nx

from config import NICE, OBSERVED_VARS
from dashboard.theme import tone_for

# Node box geometry (world units). Positions are computed from the actual
# graph's longest-path layers, so nodes never sit on top of each other.
NODE_W = 150
NODE_H = 64
GAP_X = 46
GAP_Y = 72
PAD = 26

# Fallback layering (the simulator's variable order) only if the merged
# graph is not a DAG, where longest-path layering is undefined.
_FALLBACK_LAYERS = {
    "request_rate": 0, "packet_loss": 0, "db_latency": 1, "api_latency": 2,
    "queue": 3, "cpu": 4, "memory": 4, "error_rate": 5, "availability": 6,
}

# value formatting per variable: (digits, unit). Units follow the existing
# app (ms / %, the service map's loss %, raw request_rate / queue values).
_VALUE_FMT = {
    "request_rate": (0, ""),
    "packet_loss": (2, "%"),
    "db_latency": (0, " ms"),
    "api_latency": (0, " ms"),
    "queue": (1, ""),
    "cpu": (1, "%"),
    "memory": (1, "%"),
    "error_rate": (2, "%"),
    "availability": (2, "%"),
}

# Metric tones using thresholds already present in the app:
# overview KPI cards (db 80/200, api 250/700, availability 99/95),
# service map (cpu/memory 70/90, packet loss 1/5), risk score (error >5).
# request_rate and queue have no threshold anywhere in the app, so they are
# tracked values with no metric tone -- never invented severities.
def metric_tone(node_id: str, value) -> str:
    if value is None:
        return "neutral"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "neutral"
    if node_id == "availability":
        return tone_for(v, 99, 95)
    if node_id == "api_latency":
        return tone_for(v, 250, 700, reverse=True)
    if node_id == "db_latency":
        return tone_for(v, 80, 200, reverse=True)
    if node_id in ("cpu", "memory"):
        return tone_for(v, 70, 90, reverse=True)
    if node_id == "packet_loss":
        return tone_for(v, 1, 5, reverse=True)
    if node_id == "error_rate":
        return tone_for(v, 5, 10, reverse=True)
    return "neutral"


_METRIC_STATUS = {"bad": "CRITICAL", "warn": "WARNING", "good": "NORMAL", "neutral": "TRACKED VALUE"}


def format_value(node_id: str, value) -> tuple[str, str]:
    """Return (formatted value text, unit)."""
    digits, unit = _VALUE_FMT.get(node_id, (2, ""))
    if value is None:
        return "—", unit
    try:
        return f"{float(value):,.{digits}f}", unit
    except (TypeError, ValueError):
        return "—", unit


def _row_value(row, node_id: str):
    if row is None:
        return None
    try:
        if node_id in row.index:  # pandas Series at t0
            v = row.loc[node_id]
            return None if v is None else float(v)
    except Exception:
        pass
    try:
        v = row[node_id]  # plain dict
        return None if v is None else float(v)
    except Exception:
        return None


def compute_layers(G) -> dict:
    """Longest-path layer per node from the ACTUAL graph; fallback if cyclic."""
    nodes = list(G.nodes)
    layers = None
    try:
        if nx.is_directed_acyclic_graph(G):
            layers = {n: 0 for n in nodes}
            for n in nx.topological_sort(G):
                for m in G.successors(n):
                    layers[m] = max(layers[m], layers[n] + 1)
    except Exception:
        layers = None
    if layers is None:
        layers = {n: _FALLBACK_LAYERS.get(n, 3) for n in nodes}
    return layers


def _preferred_order(node_id: str) -> int:
    return OBSERVED_VARS.index(node_id) if node_id in OBSERVED_VARS else len(OBSERVED_VARS) + 1


def compute_positions(G, layers: dict):
    """Top-left (x, y) per node plus world size. Layer-mates are spread
    vertically with fixed gaps, so labels can never overlap."""
    by_layer: dict[int, list] = {}
    for n in G.nodes:
        by_layer.setdefault(int(layers.get(n, 0)), []).append(n)
    for members in by_layer.values():
        members.sort(key=lambda n: (_preferred_order(n), str(n)))

    max_layer = max(by_layer) if by_layer else 0
    max_per_layer = max((len(m) for m in by_layer.values()), default=1)
    world_h = max(500, PAD * 2 + max_per_layer * NODE_H + (max_per_layer - 1) * GAP_Y)
    world_w = PAD * 2 + (max_layer + 1) * NODE_W + max_layer * GAP_X

    pos = {}
    for layer, members in by_layer.items():
        block_h = len(members) * NODE_H + (len(members) - 1) * GAP_Y
        y0 = (world_h - block_h) / 2.0
        x = PAD + layer * (NODE_W + GAP_X)
        for i, n in enumerate(members):
            pos[n] = (round(float(x), 1), round(float(y0 + i * (NODE_H + GAP_Y)), 1))
    return pos, round(float(world_w), 1), round(float(world_h), 1)


def _edge_visual(status) -> str:
    s = str(status or "")
    if "discovered + simulator-known" == s:
        return "both"
    if "not in ground truth" in s:
        return "hypothesis"
    return "truth_only"


def build_graph_payload(G, row=None, path=None, root=None, candidates=None) -> dict:
    """Serialize G + current values + recovered path for the frontend component.

    ``path`` and ``root`` must come from the backend
    (``propagation_path`` / scenario root) -- nothing is hard-coded here.
    """
    path = [p for p in (path or []) if p in G]
    path_set = set(path)
    path_edges = set(zip(path, path[1:]))
    path_index = {n: i for i, n in enumerate(path)}
    candidates = list(candidates or [])

    layers = compute_layers(G)
    pos, world_w, world_h = compute_positions(G, layers)

    descendants_of_path = set()
    for n in path:
        try:
            descendants_of_path |= nx.descendants(G, n)
        except Exception:
            pass
    descendants_of_path -= path_set

    nodes = []
    for n in G.nodes:
        value = _row_value(row, n)
        value_text, unit = format_value(n, value)
        tone = metric_tone(n, value)
        # Neo-Brutalist visual tone from ACTUAL signals only:
        # red = critical metric or the incident root; amber = warning metric;
        # black = on the recovered path (sink stays white = downstream outcome);
        # white = neutral / downstream.
        if tone == "bad" or (root is not None and n == root):
            visual = "critical"
        elif tone == "warn":
            visual = "warning"
        elif n in path_set and n != "availability":
            visual = "black"
        else:
            visual = "white"
        nodes.append({
            "id": n,
            "label": NICE.get(n, n),
            "value": round(float(value), 4) if value is not None else None,
            "value_text": value_text,
            "unit": unit,
            "metric_tone": tone,
            "metric_status": _METRIC_STATUS.get(tone, "TRACKED VALUE"),
            "visual_tone": visual,
            "layer": int(layers.get(n, 0)),
            "x": pos[n][0],
            "y": pos[n][1],
            "on_path": n in path_set,
            "path_index": path_index.get(n),
            "is_root": bool(root is not None and n == root),
            "is_candidate_root": n in candidates,
            "is_downstream_of_path": n in descendants_of_path,
            "upstream": sorted(G.predecessors(n), key=lambda m: (_preferred_order(m), str(m))),
            "downstream": sorted(G.successors(n), key=lambda m: (_preferred_order(m), str(m))),
        })

    edges = []
    for u, v, d in G.edges(data=True):
        strength = d.get("strength")
        q = d.get("q")
        edges.append({
            "source": u,
            "target": v,
            "source_label": NICE.get(u, u),
            "target_label": NICE.get(v, v),
            "status": d.get("status"),
            "visual": _edge_visual(d.get("status")),
            "lag": int(d["lag"]) if d.get("lag") is not None else None,
            "strength": round(float(strength), 4) if strength is not None else None,
            "q_value": float(q) if q is not None else None,
            "on_path": (u, v) in path_edges,
        })

    structure_sig = "|".join(
        [f"n:{n['id']}@{n['layer']}" for n in nodes]
        + [f"e:{e['source']}->{e['target']}:{e['status']}" for e in edges]
        + [f"p:{'>'.join(path)}"]
    )
    data_sig = "|".join(f"{n['id']}={n['value_text']}{n['unit']}:{n['metric_tone']}" for n in nodes)

    return {
        "nodes": nodes,
        "edges": edges,
        "path": path,
        "path_labels": [NICE.get(p, p) for p in path],
        "root": root,
        "candidates": candidates,
        "world": {"width": world_w, "height": world_h, "node_width": NODE_W, "node_height": NODE_H},
        "structure_signature": structure_sig,
        "data_signature": data_sig,
    }


def _edge_evidence(u, v, attrs: dict) -> dict:
    status = attrs.get("status")
    visual = _edge_visual(status)
    lag = int(attrs["lag"]) if attrs.get("lag") is not None else None
    strength = attrs.get("strength")
    q = attrs.get("q")
    if visual == "both":
        reading = ("Recovered by discovery AND present in the simulator's ground-truth "
                   "structure. Still a model hypothesis for any real system.")
    elif visual == "hypothesis":
        reading = ("Discovered hypothesis only -- NOT in the simulator ground truth. "
                   "Treat as a possible false edge until independently supported.")
    else:
        reading = ("Simulator-known edge that discovery did not recover at the current "
                   "settings. Shown from known structure, not from this run's discovery.")
    return {
        "source": u, "source_label": NICE.get(u, u),
        "target": v, "target_label": NICE.get(v, v),
        "status": status, "visual": visual, "lag": lag,
        "strength": round(float(strength), 4) if strength is not None else None,
        "q_value": float(q) if q is not None else None,
        "evidence": reading,
    }


def node_detail(G, node_id: str, row=None, path=None, root=None, candidates=None, disc=None) -> dict:
    """Everything the explanation panel and the AI assistant may say about a node.

    Built only from G, the discovered-edge table and the current row.
    """
    path = [p for p in (path or []) if p in G]
    candidates = list(candidates or [])
    value = _row_value(row, node_id)
    value_text, unit = format_value(node_id, value)
    tone = metric_tone(node_id, value)
    label = NICE.get(node_id, node_id)

    upstream = [_edge_evidence(u, node_id, G.edges[(u, node_id)]) for u in G.predecessors(node_id)] \
        if node_id in G else []
    downstream = [_edge_evidence(node_id, v, G.edges[(node_id, v)]) for v in G.successors(node_id)] \
        if node_id in G else []
    # deterministic, readable ordering
    upstream.sort(key=lambda e: (_preferred_order(e["source"]), e["source"]))
    downstream.sort(key=lambda e: (_preferred_order(e["target"]), e["target"]))

    disc_rows = []
    if disc is not None and node_id in G:
        try:
            touched = disc[(disc["source"] == node_id) | (disc["target"] == node_id)]
            for r in touched.itertuples():
                disc_rows.append({
                    "source": str(r.source), "target": str(r.target),
                    "lag": int(r.lag) if getattr(r, "lag", None) is not None else None,
                    "strength": round(float(r.strength), 4) if getattr(r, "strength", None) is not None else None,
                    "q_value": float(r.q_value) if getattr(r, "q_value", None) is not None else None,
                    "status": str(getattr(r, "status", "") or ""),
                })
        except Exception:
            disc_rows = []

    on_path = node_id in path
    roles = []
    if root is not None and node_id == root:
        roles.append("SIMULATED ROOT CAUSE")
    elif node_id in candidates:
        roles.append("CANDIDATE UPSTREAM DRIVER")
    if on_path:
        roles.append(f"STEP {path.index(node_id) + 1} OF {len(path)} ON RECOVERED PATH")
    if node_id == "availability":
        roles.append("TERMINAL OUTCOME (SINK)")
    elif downstream and not on_path:
        roles.append("UPSTREAM OF DOWNSTREAM EFFECTS")
    if not roles:
        roles.append("CONNECTED VARIABLE")

    # Plain-language causal role, phrased as hypothesis (edges are candidates).
    sentences = []
    up_labels = [e["source_label"] for e in upstream]
    down_labels = [e["target_label"] for e in downstream]
    if up_labels:
        sentences.append(f"In this graph {label} is influenced (as a candidate hypothesis) by "
                         f"{', '.join(up_labels)} at the stated lags.")
    else:
        sentences.append(f"No incoming edges are currently shown for {label}; anything that moves it "
                         f"in this view arrives from outside the represented variables.")
    if down_labels:
        sentences.append(f"Changes in {label} are hypothesised to propagate onward to "
                         f"{', '.join(down_labels)}.")
    else:
        sentences.append(f"{label} has no downstream edges in the current graph.")
    if on_path:
        chain = " → ".join(NICE.get(p, p) for p in path)
        sentences.append(f"It lies on the recovered propagation path {chain}.")
    elif root is not None and node_id == root:
        sentences.append(f"It is the scenario root-cause variable used to trace the recovered path to Availability.")
    sentences.append("Edges are lagged candidate relationships from discovery overlaid on the simulator's "
                     "known structure -- not proven production causality.")

    evidence = [f"{e['source_label']} → {e['target_label']}: {e['evidence']}" for e in upstream + downstream]
    if disc_rows:
        evidence.append(f"{len(disc_rows)} discovered-edge row(s) touch this node in the discovery table "
                        f"(strength / q-value shown there and in the edge list).")

    return {
        "id": node_id,
        "label": label,
        "value": round(float(value), 4) if value is not None else None,
        "value_text": value_text,
        "unit": unit,
        "metric_tone": tone,
        "metric_status": _METRIC_STATUS.get(tone, "TRACKED VALUE"),
        "roles": roles,
        "on_path": on_path,
        "path_index": path.index(node_id) if on_path else None,
        "path_length": len(path),
        "is_root": bool(root is not None and node_id == root),
        "is_candidate_root": node_id in candidates,
        "upstream": upstream,
        "downstream": downstream,
        "upstream_labels": up_labels,
        "downstream_labels": down_labels,
        "causal_role": " ".join(sentences),
        "evidence": evidence,
        "discovered_rows_touching_node": disc_rows,
    }
