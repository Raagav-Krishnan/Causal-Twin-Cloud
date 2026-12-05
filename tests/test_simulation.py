import numpy as np
from data_generator.cloud_simulator import make_episode
from digital_twin.structural_model import simulate, to_frame, pool_effect
from digital_twin.what_if_simulator import compare, monte_carlo


def test_reproducible():
    a = to_frame(simulate(make_episode("db_latency", 3)))
    b = to_frame(simulate(make_episode("db_latency", 3)))
    assert a.equals(b)


def test_db_incident_cascades_in_order():
    df = to_frame(simulate(make_episode("db_latency", 7)))
    first = {c: int(df.index[df[c] > thr][0]) for c, thr in [("db_latency", 150), ("api_latency", 300), ("cpu", 60)]}
    assert first["db_latency"] < first["api_latency"] <= first["cpu"]
    assert df.failure.sum() > 10 and df.availability.min() < 95


def test_do_replaces_equation_and_propagates_downstream():
    ep = make_episode("db_latency", 7)
    base, cf = compare(ep, {"db_latency": 80.0}, t0=42, horizon=40)
    assert np.allclose(cf.db_latency.iloc[42:], 80.0)          # equation replaced
    assert cf.api_latency.iloc[50:].mean() < 0.3 * base.api_latency.iloc[50:].mean()   # downstream effect
    assert np.allclose(base.iloc[:42].values, cf.iloc[:42].values)   # nothing changes before t0 (same noise)


def test_pool_has_guardrail_nonmonotone():
    assert pool_effect(2.0) < pool_effect(1.0) and pool_effect(3.0) > pool_effect(2.0)


def test_scale_up_does_not_fix_db_root_cause():
    ep = make_episode("db_latency", 7)
    none, scale = monte_carlo(ep, None, 42), monte_carlo(ep, {"capacity": 3.0}, 42)
    fix = monte_carlo(ep, {"db_latency": 100.0}, 42)
    assert scale["fail_share"] > 0.3 and fix["fail_share"] < 0.05 < none["fail_share"]
