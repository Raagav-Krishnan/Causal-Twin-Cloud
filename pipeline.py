"""End-to-end pipeline: generate -> split -> predict -> discover -> estimate -> validate interventions on held-out episodes."""
from __future__ import annotations
import json, sys
import numpy as np
from config import *
from data_generator.cloud_simulator import generate_dataset
from prediction import failure_model as fm
from prediction.anomaly_detection import fit_isolation_forest
from causal_engine.discovery import discover
from causal_engine.validation import graph_metrics
from causal_engine.causal_graph import build_graph
from causal_engine.effect_estimation import estimate_db_to_api
from digital_twin.what_if_simulator import monte_carlo
from digital_twin.scenario_manager import load_scenario
from optimization.intervention_engine import evaluate_all
from optimization.recommendation import recommend


def run_all(seed=SEED, n_episodes=N_EPISODES, split=TRAIN_SPLIT, prefer="pcmci", verbose=False):
    data = generate_dataset(n_episodes, seed)
    train_eps, test_eps = data[:split], data[split:]
    tr, te = [d for _, d in train_eps], [d for _, d in test_eps]
    res = {"seed": seed, "n_train": len(tr), "n_test": len(te)}
    clf = fm.train(tr)
    res["prediction"] = fm.evaluate(clf, te)
    iso = fit_isolation_forest([d for e, d in train_eps if e.scenario == "normal"])
    disc = discover(tr, alpha=DISCOVERY_ALPHA, prefer=prefer)
    res["discovery"] = graph_metrics(disc)
    res["discovery"]["method"] = disc.method.iloc[0] if len(disc) else "none"
    effect = estimate_db_to_api(tr)
    res["effect_estimation"] = effect
    # --- held-out intervention validation: twin with ESTIMATED coefficients vs TRUE SCM ---
    est_coef = {"api_db": effect["estimate"] / 0.7}
    errs, success, n = [], 0, 0
    for ep, df in test_eps:
        if ep.scenario != "db_latency":
            continue
        t0 = int(df.index[(df.api_latency > 300) | (df.risk > 0.3)][0])
        do = {"db_latency": 150.0}
        true = monte_carlo(ep, do, t0, M=200, jitter=0.0, seed=1)
        twin = monte_carlo(ep, do, t0, M=200, jitter=0.0, seed=1, coef=est_coef)
        errs.append(abs(true["mean_api_latency"] - twin["mean_api_latency"]) / max(true["mean_api_latency"], 1))
        _, tab, _ = evaluate_all(ep, df, t0, M=150, coef=est_coef)          # recommend using the estimated twin
        feas = tab[tab.feasible]
        if len(feas):
            c = [c for c in __import__("optimization.cost_model", fromlist=["x"]).build_candidates() if c.name == feas.iloc[0]["name"]][0]
            truth = monte_carlo(ep, c.do, t0, M=300, seed=99)              # verify under TRUE coefficients, fresh noise
            success += truth["fail_share"] <= 0.05 + 0.02
        n += 1
    res["intervention_validation"] = dict(n_heldout_db_episodes=n, mean_rel_error_api_latency=float(np.mean(errs)) if errs else None,
                                          recommendation_success_rate=success / n if n else None)
    res["anomaly_detector_flag_rate_on_incident_test"] = float(np.mean([
        (iso.decision_function(d[OBSERVED_VARS]) < 0).mean() for e, d in test_eps if e.scenario != "normal"]))
    res["_objects"] = dict(clf=clf, iso=iso, disc=disc, effect=effect, data=data)
    return res


def public(res):
    r = {k: v for k, v in res.items() if not k.startswith("_")}
    return json.loads(json.dumps(r, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o)))


if __name__ == "__main__":
    r = run_all(prefer="pcmci" if "--var" not in sys.argv else "var")
    out = public(r)
    print(json.dumps(out, indent=2))
    json.dump(out, open("docs/results.json", "w"), indent=2)
