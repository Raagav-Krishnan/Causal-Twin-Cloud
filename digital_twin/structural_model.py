"""Structural Causal Model (SCM) of the ShopSphere cloud stack.

ALL equations and coefficients are SIMULATED PROTOTYPE ASSUMPTIONS, not production laws.
Every endogenous variable is a function of its direct causes (lag 1 unless stated) plus an
exogenous noise term. An intervention do(X=x) REPLACES the structural equation of X.
The simulator is vectorised over M parallel Monte-Carlo runs (arrays of shape (T, M)).
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from config import FAILURE_THRESHOLD

STATE = ["db_latency", "api_latency", "queue", "cpu", "memory", "error_rate", "availability"]
NOISE_SD = dict(db_latency=2.0, api_latency=8.0, queue=1.5, cpu=1.2, memory=0.8,
                error_rate=0.10, availability=0.05, risk=0.03)
NOISE_IDX = {k: i for i, k in enumerate(["db_latency", "api_latency", "queue", "cpu", "memory",
                                           "error_rate", "availability", "risk"])}
BASELINE = dict(db_latency=40.0, api_latency=104.0, queue=8.0, cpu=36.0, memory=42.0,
                error_rate=0.6, availability=99.3)

# Ground-truth lagged cross-variable edges (source, target, lag). Autoregressive terms omitted.
GROUND_TRUTH_EDGES = [
    ("request_rate", "db_latency", 1), ("request_rate", "queue", 1), ("request_rate", "cpu", 1),
    ("packet_loss", "api_latency", 1), ("packet_loss", "error_rate", 1),
    ("db_latency", "api_latency", 1), ("api_latency", "queue", 1),
    ("queue", "cpu", 1), ("queue", "memory", 1),
    ("cpu", "error_rate", 1), ("memory", "error_rate", 1),
    ("error_rate", "availability", 1),
]
FAILURE_PARENTS = [("cpu", "failure", 1), ("memory", "failure", 1), ("api_latency", "failure", 1),
                   ("error_rate", "failure", 1)]

DEFAULT_COEF = dict(db_base=34.0, db_req=0.03, api_base=20.0, api_db=2.0, api_loss=20.0,
                    q_api=0.06, q_base=5.0, cpu_base=25.0, cpu_q=0.35, cpu_req=0.04,
                    mem_base=40.0, mem_q=0.25, err_cpu=0.25, err_mem=0.15, err_loss=4.0,
                    avail_err=1.1)


def pool_effect(pool):
    """Multiplier on the DB-shock magnitude as a function of connection-pool size (1.0 = current).
    Larger pool reduces contention up to ~2x, beyond that it overloads the DB (guardrail demo)."""
    pool = np.asarray(pool, dtype=float)
    relief = 0.45 * np.clip((pool - 1.0) / 1.0, 0, 1)
    overload = 0.60 * np.maximum(pool - 2.0, 0)
    return 1.0 - relief + overload


def risk_score(cpu, mem, api, err=0.0):
    """Deterministic SIMULATED risk score (~[0,1]); not a calibrated real-world probability.
    Composite of resource pressure, API latency and a hard error-rate SLO breach term."""
    return (0.25 * np.clip((cpu - 60) / 40, 0, 1) + 0.20 * np.clip((mem - 60) / 40, 0, 1)
            + 0.45 * np.clip((api - 500) / 1500, 0, 1) + 0.60 * np.clip((err - 5) / 10, 0, 1))


@dataclass
class Episode:
    """One simulated incident episode: exogenous inputs + frozen noise (for abduction)."""
    exog: dict                 # arrays (T,): request_rate, packet_loss, capacity, db_pool, db_shock
    noise: np.ndarray          # (T, 8) standard normal draws
    scenario: str = "db_latency"
    root_cause: str = "db_latency"
    meta: dict = field(default_factory=dict)

    @property
    def T(self):
        return len(self.exog["request_rate"])


def simulate(ep: Episode, do: dict | None = None, t0: int = 0, M: int = 1,
             resample_after: int | None = None, rng: np.random.Generator | None = None,
             coef: dict | None = None, coef_jitter: float = 0.0):
    """Run the SCM. `do` maps variable -> scalar/array(T,) forced from step t0 onward.
    Noise is held fixed (abduction) unless resample_after is given (Monte-Carlo from that step).
    coef_jitter>0 multiplies key coefficients by U(1-j,1+j) per run (parametric sensitivity)."""
    do = do or {}
    C = dict(DEFAULT_COEF, **(coef or {}))
    rng = rng or np.random.default_rng(0)
    T = ep.T
    Cm = {k: np.full(M, v) for k, v in C.items()}
    if coef_jitter > 0:
        for k in ("api_db", "q_api", "cpu_q", "err_cpu", "mem_q"):
            Cm[k] = C[k] * rng.uniform(1 - coef_jitter, 1 + coef_jitter, M)
    Z = np.repeat(ep.noise[:, :, None], M, axis=2)          # (T, 8, M)
    if resample_after is not None:
        Z[resample_after:] = rng.standard_normal(Z[resample_after:].shape)

    def exo(name):
        a = np.array(ep.exog[name], dtype=float).copy()
        if name in do:
            v = do[name]
            a[t0:] = np.asarray(v, dtype=float)[t0:] if np.ndim(v) else float(v)
        return a
    req, loss, cap, pool = exo("request_rate"), exo("packet_loss"), exo("capacity"), exo("db_pool")
    shock = np.array(ep.exog["db_shock"], dtype=float)

    out = {k: np.zeros((T, M)) for k in STATE + ["risk", "failure"]}
    prev = {k: np.full(M, BASELINE[k]) for k in STATE}
    sd = NOISE_SD
    for t in range(T):
        pr, pl = (req[t - 1] if t else req[0]), (loss[t - 1] if t else loss[0])
        z = Z[t]
        n = lambda k: sd[k] * z[NOISE_IDX[k]]
        s = {}
        s["db_latency"] = 0.5 * prev["db_latency"] + 0.5 * (Cm["db_base"] + Cm["db_req"] * pr
                          + shock[t] * pool_effect(pool[t])) + n("db_latency")
        s["api_latency"] = 0.3 * prev["api_latency"] + 0.7 * (Cm["api_base"] + Cm["api_db"] * prev["db_latency"]
                          + Cm["api_loss"] * pl) + n("api_latency")
        s["queue"] = np.maximum(0, 0.4 * prev["queue"] + Cm["q_api"] * np.maximum(prev["api_latency"] - 100, 0) * (pr / 200)
                                + Cm["q_base"] * pr / 200 + n("queue"))
        s["cpu"] = np.clip(0.3 * prev["cpu"] + 0.7 * (Cm["cpu_base"] + Cm["cpu_q"] * prev["queue"]
                           + Cm["cpu_req"] * pr) / cap[t] + n("cpu"), 0, 100)
        s["memory"] = np.clip(0.8 * prev["memory"] + 0.2 * (Cm["mem_base"] + Cm["mem_q"] * prev["queue"]) + n("memory"), 0, 100)
        s["error_rate"] = np.clip(0.2 + Cm["err_cpu"] * np.maximum(prev["cpu"] - 60, 0)
                                  + Cm["err_mem"] * np.maximum(prev["memory"] - 60, 0)
                                  + Cm["err_loss"] * pl + n("error_rate"), 0, 100)
        s["availability"] = np.clip(100 - Cm["avail_err"] * prev["error_rate"] + n("availability"), 0, 100)
        r = risk_score(prev["cpu"], prev["memory"], prev["api_latency"], prev["error_rate"]) + n("risk")
        if t >= t0:                      # do-operator: replace structural equations
            for k, v in do.items():
                if k in STATE:
                    s[k] = np.broadcast_to(np.asarray(v, dtype=float)[t] if np.ndim(v) else float(v), (M,)).copy()
        for k in STATE:
            out[k][t] = s[k]
        out["risk"][t] = r
        out["failure"][t] = (r > FAILURE_THRESHOLD).astype(float)
        prev = s
    out["request_rate"] = np.repeat(req[:, None], M, 1)
    out["packet_loss"] = np.repeat(loss[:, None], M, 1)
    return out


def to_frame(sim: dict, m: int = 0):
    import pandas as pd
    cols = ["request_rate", "packet_loss", "db_latency", "api_latency", "queue", "cpu", "memory",
            "error_rate", "availability", "risk", "failure"]
    df = pd.DataFrame({c: sim[c][:, m] for c in cols})
    df.index.name = "t"
    return df
