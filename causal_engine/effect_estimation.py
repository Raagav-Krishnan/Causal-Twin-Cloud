"""Observational effect estimation with explicit assumptions + refutation.
Estimand: effect of db_latency(t-1) on api_latency(t), backdoor-adjusted for api_latency(t-1) and packet_loss(t-1).
Primary: numpy OLS (always available). Optional cross-check: DoWhy (if installed)."""
from __future__ import annotations
import numpy as np, pandas as pd
from digital_twin.structural_model import DEFAULT_COEF


def _design(frames):
    rows = []
    for d in frames:
        rows.append(pd.DataFrame(dict(y=d.api_latency.values[1:], x=d.db_latency.values[:-1],
                                      y_prev=d.api_latency.values[:-1], loss_prev=d.packet_loss.values[:-1])))
    return pd.concat(rows, ignore_index=True)


def _ols(df, cols):
    X = np.column_stack([df[c] for c in cols] + [np.ones(len(df))])
    beta, *_ = np.linalg.lstsq(X, df.y.values, rcond=None)
    res = df.y.values - X @ beta
    cov = np.linalg.pinv(X.T @ X) * (res @ res) / (len(df) - X.shape[1])
    return beta, np.sqrt(np.diag(cov))


def estimate_db_to_api(frames, seed=0):
    df = _design(frames)
    beta, se = _ols(df, ["x", "y_prev", "loss_prev"])
    est, s = float(beta[0]), float(se[0])
    rng = np.random.default_rng(seed)
    placebo = df.copy(); placebo["x"] = rng.permutation(placebo["x"].values)          # placebo treatment
    pb, _ = _ols(placebo, ["x", "y_prev", "loss_prev"])
    subs = []
    for _ in range(20):                                                                 # random subset refuter
        sub = df.sample(frac=0.7, random_state=int(rng.integers(1e9)))
        subs.append(_ols(sub, ["x", "y_prev", "loss_prev"])[0][0])
    naive, _ = _ols(df, ["x"])
    truth = 0.7 * DEFAULT_COEF["api_db"]                       # known SCM direct effect per step (simulated truth)
    out = dict(estimate=est, ci95=(est - 1.96 * s, est + 1.96 * s), naive_unadjusted=float(naive[0]),
               placebo_estimate=float(pb[0]), subset_range=(float(min(subs)), float(max(subs))),
               simulator_truth=truth, abs_error=abs(est - truth),
               assumptions="Linear, lag-1, no unobserved confounders of db_latency→api_latency; adjustment {api_latency(t-1), packet_loss(t-1)}.")
    try:                                                          # optional DoWhy cross-check
        from dowhy import CausalModel
        m = CausalModel(data=df, treatment="x", outcome="y", common_causes=["y_prev", "loss_prev"])
        est_d = m.estimate_effect(m.identify_effect(), method_name="backdoor.linear_regression")
        out["dowhy_estimate"] = float(est_d.value)
    except Exception:
        out["dowhy_estimate"] = None
    return out
