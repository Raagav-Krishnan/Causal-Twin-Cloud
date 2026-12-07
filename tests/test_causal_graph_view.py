"""Presentation payload for the Neo-Brutalist causal graph component.

These tests pin the contract between app.py and components/causal_graph:
the payload must carry the ACTUAL graph/path/values (nothing hard-coded),
positions must not overlap, tones must follow the existing thresholds, and
node details must be built only from the graph + discovery table.
"""
import pandas as pd

from causal_engine.causal_graph import build_graph, propagation_path, candidate_root_causes
from dashboard.causal_graph_view import build_graph_payload, compute_layers, node_detail


def _sample():
    disc = pd.DataFrame([
        {"source": "db_latency", "target": "api_latency", "lag": 1, "strength": 0.9, "q_value": 1e-9,
         "method": "test", "status": "discovered + simulator-known"},
        {"source": "cpu", "target": "availability", "lag": 1, "strength": 0.2, "q_value": 1e-4,
         "method": "test", "status": "discovered hypothesis (not in ground truth)"},
    ])
    G = build_graph(disc)
    row = {
        "request_rate": 210.0, "packet_loss": 0.2, "db_latency": 900.0, "api_latency": 1200.0,
        "queue": 30.0, "cpu": 95.0, "memory": 45.0, "error_rate": 12.0, "availability": 88.0,
    }
    path = propagation_path(G, "db_latency", "availability")
    return G, disc, row, path


def test_payload_preserves_actual_graph_path_and_values():
    G, disc, row, path = _sample()
    payload = build_graph_payload(G, row, path, "db_latency", candidate_root_causes(G))

    assert {n["id"] for n in payload["nodes"]} == set(G.nodes)
    assert {(e["source"], e["target"]) for e in payload["edges"]} == set(G.edges)
    assert payload["path"] == path  # backend path, never a hard-coded sequence
    assert path[0] == "db_latency" and path[-1] == "availability"

    db = next(n for n in payload["nodes"] if n["id"] == "db_latency")
    assert db["value"] == 900.0 and db["value_text"] == "900" and db["unit"] == " ms"
    # path edges are flagged from the actual path pairs, unrelated edges are not
    on_path = {(e["source"], e["target"]) for e in payload["edges"] if e["on_path"]}
    assert on_path == set(zip(path, path[1:]))


def test_positions_do_not_overlap_and_layers_follow_graph():
    G, disc, row, path = _sample()
    layers = compute_layers(G)
    assert layers["db_latency"] < layers["api_latency"] < layers["availability"]

    payload = build_graph_payload(G, row, path, "db_latency", [])
    nw, nh = payload["world"]["node_width"], payload["world"]["node_height"]
    boxes = [(n["x"], n["y"], n["x"] + nw, n["y"] + nh) for n in payload["nodes"]]
    for i, a in enumerate(boxes):
        for b in boxes[i + 1:]:
            overlap = a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]
            assert not overlap
    assert all(0 <= x and x2 <= payload["world"]["width"] for x, _, x2, _ in boxes)
    assert all(0 <= y and y2 <= payload["world"]["height"] for _, y, _, y2 in boxes)


def test_node_tones_follow_existing_metric_thresholds():
    G, disc, row, path = _sample()
    payload = build_graph_payload(G, row, path, "db_latency", [])
    by_id = {n["id"]: n for n in payload["nodes"]}

    assert by_id["db_latency"]["metric_status"] == "CRITICAL"
    assert by_id["db_latency"]["visual_tone"] == "critical"
    assert by_id["availability"]["visual_tone"] == "critical"  # 88% < 95
    assert by_id["cpu"]["visual_tone"] == "critical"  # 95% >= 90 crit band
    assert by_id["queue"]["visual_tone"] == "black"  # tracked value, on recovered path
    assert by_id["memory"]["visual_tone"] == "white"  # normal value, off the shortest path
    assert by_id["packet_loss"]["visual_tone"] == "white"  # normal, not on this path
    # no threshold exists in the app for these two -- must not invent severities
    assert by_id["queue"]["metric_status"] == "TRACKED VALUE"
    assert by_id["request_rate"]["metric_status"] == "TRACKED VALUE"


def test_node_detail_uses_actual_neighbours_and_evidence():
    G, disc, row, path = _sample()
    detail = node_detail(G, "api_latency", row, path, "db_latency", candidate_root_causes(G), disc)

    assert detail["value_text"] == "1,200"
    assert "DB latency" in detail["upstream_labels"]
    assert "Request queue" in detail["downstream_labels"]
    assert detail["on_path"] is True
    assert "candidate" in detail["causal_role"].lower()
    assert any("DB latency" in ev for ev in detail["evidence"])
    # discovered rows touching the node are surfaced, with their q-values
    assert any(r["source"] == "db_latency" and r["target"] == "api_latency"
               for r in detail["discovered_rows_touching_node"])


def test_node_detail_hypothesis_edge_is_flagged_not_proven():
    G, disc, row, path = _sample()
    detail = node_detail(G, "cpu", row, path, "db_latency", [], disc)
    hypo = [e for e in detail["downstream"] if e["target"] == "availability"]
    assert hypo and hypo[0]["visual"] == "hypothesis"
    assert "NOT in the simulator ground truth" in hypo[0]["evidence"]
