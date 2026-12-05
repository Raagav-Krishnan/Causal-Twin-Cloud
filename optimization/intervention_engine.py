"""Rank interventions: minimise cost s.t. simulated failure share <= tau and safety/feasibility constraints."""
from __future__ import annotations
import pandas as pd
from digital_twin.what_if_simulator import monte_carlo
from optimization.cost_model import build_candidates, CUSTOMER_PENALTY_PER_DROP_SHARE


def telemetry_evidence(df, t0):
    w = df.iloc[max(0, t0 - 2):t0 + 1]      # last 3 observed steps (no look-ahead)
    return dict(db_slow=bool(w.db_latency.mean() > 150), loss_high=bool(w.packet_loss.mean() > 1.0),
                traffic_high=bool(w.request_rate.mean() > 350))


def evaluate_all(ep, df, t0, tau=0.05, horizon=40, M=300, coef=None):
    ev = telemetry_evidence(df, t0)
    base = monte_carlo(ep, None, t0, horizon, M, coef=coef)
    rows = []
    for c in build_candidates():
        r = monte_carlo(ep, c.do, t0, horizon, M, coef=coef)
        drop = 0.0
        if c.family == "rate_limit":     # share of natural traffic dropped over the horizon
            nat = ep.exog["request_rate"][t0:t0 + horizon]
            thr = c.do["request_rate"](ep)[t0:t0 + horizon]
            drop = float(((nat - thr) / nat).mean())
        cost = c.cost + CUSTOMER_PENALTY_PER_DROP_SHARE * drop
        reasons = []
        if c.requires and not ev.get(c.requires, False):
            reasons.append(f"no telemetry evidence ({c.requires})")
        for k, lim in c.safety.items():
            val = drop if k == "drop_share" else c.do.get(k, 0)
            if val > lim:
                reasons.append(f"violates safety cap {k}≤{lim}")
        if r["fail_share"] > tau:
            reasons.append(f"misses reliability target (fail share {r['fail_share']:.2f} > τ={tau})")
        rows.append(dict(name=c.name, family=c.family, cost=round(cost, 2), drop_share=round(drop, 3), **r,
                         feasible=not reasons, reasons="; ".join(reasons), mechanism=c.mechanism, guardrail=c.guardrail))
    df_out = pd.DataFrame(rows)
    ranked = df_out[df_out.feasible].sort_values(["cost", "fail_share"])
    rest = df_out[~df_out.feasible].sort_values("fail_share")
    return base, pd.concat([ranked, rest], ignore_index=True), ev
