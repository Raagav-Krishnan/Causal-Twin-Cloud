from digital_twin.scenario_manager import load_scenario
from optimization.intervention_engine import evaluate_all


def best(sc):
    ep, df, t0 = load_scenario(sc)
    _, tab, _ = evaluate_all(ep, df, t0, M=150)
    return tab[tab.feasible].iloc[0], tab


def test_db_incident_prefers_db_fix_over_scaling():
    b, tab = best("db_latency")
    assert b.family in ("db_query", "db_pool", "combo")
    assert not tab[tab.family == "scale"].feasible.any()


def test_packet_loss_prefers_network_fix():
    assert best("packet_loss")[0].family == "network"


def test_unsafe_candidates_never_recommended():
    for sc in ("db_latency", "traffic_surge", "packet_loss"):
        b, tab = best(sc)
        assert "x3.0" not in b["name"] or b.family == "scale"       # pool x3 is unsafe
        assert not tab[(tab.family == "db_pool") & tab.name.str.contains("3.0")].feasible.any()
