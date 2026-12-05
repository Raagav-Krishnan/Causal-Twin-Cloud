from optimization.intervention_engine import evaluate_all
from causal_engine.causal_graph import propagation_path
from explainability.explanation import explain


def recommend(ep, df, t0, G, effect=None, tau=0.05, horizon=40, M=300, coef=None):
    base, table, ev = evaluate_all(ep, df, t0, tau, horizon, M, coef)
    feas = table[table.feasible]
    if feas.empty:
        return base, table, None
    best = feas.iloc[0]
    root = ep.root_cause if ep.root_cause != "none" else "db_latency"
    path = propagation_path(G, root, "availability")
    return base, table, explain(best, base, None, path, effect, tau, ev)
