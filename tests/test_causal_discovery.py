from data_generator.cloud_simulator import generate_dataset
from causal_engine.discovery import discover
from causal_engine.validation import graph_metrics
from causal_engine.effect_estimation import estimate_db_to_api


def test_discovery_beats_chance_and_is_directional():
    frames = [d for _, d in generate_dataset(20, 7)]
    m = graph_metrics(discover(frames, alpha=1e-6))
    assert m["precision"] >= 0.7 and m["recall"] >= 0.5
    assert ("db_latency", "api_latency") not in m["missed_edges"]      # core edge of the primary scenario


def test_effect_estimate_close_to_truth_and_placebo_null():
    frames = [d for _, d in generate_dataset(20, 7)]
    e = estimate_db_to_api(frames)
    assert e["abs_error"] < 0.05 and abs(e["placebo_estimate"]) < 0.05
