"""Candidate interventions. ALL cost / effort numbers are ILLUSTRATIVE cost units (CU), not vendor pricing."""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np


@dataclass
class Candidate:
    name: str
    family: str
    do: dict
    cost: float                       # illustrative CU
    mechanism: str
    guardrail: str
    requires: str | None = None       # telemetry evidence required to be feasible
    safety: dict = field(default_factory=dict)   # e.g. {"db_pool": 2.5}


def build_candidates():
    c = []
    for tgt, eff in ((150, 4.0), (80, 6.0)):
        c.append(Candidate(f"DB query/index optimisation (→{tgt} ms)", "db_query", {"db_latency": float(tgt)}, eff,
                           "Removes the slow-query bottleneck so DB latency stays near the target.",
                           "Needs a real query/index bottleneck; engineering effort and rollout risk.", requires="db_slow"))
    for p in (1.5, 2.0, 3.0):
        c.append(Candidate(f"Increase DB connection pool (x{p})", "db_pool", {"db_pool": p}, 1.0,
                           "Reduces connection contention (diminishing returns, overload beyond ~2x).",
                           "Too large a pool overloads the database; capped at 2.5x.", requires="db_slow", safety={"db_pool": 2.5}))
    for cap in (1.5, 2.0, 3.0):
        c.append(Candidate(f"Scale compute capacity (x{cap})", "scale", {"capacity": cap}, 8.0 * (cap - 1),
                           "Adds CPU headroom, reducing saturation downstream.",
                           "Costly; does not remove an upstream database bottleneck.", safety={"capacity": 4.0}))
    for lim in (170.0, 140.0):
        c.append(Candidate(f"Rate-limit traffic (≤{int(lim)} req/s)", "rate_limit",
                           {"request_rate": (lambda ep, lim=lim: np.minimum(ep.exog["request_rate"], lim))}, 0.0,
                           "Reduces request pressure and queue growth.",
                           "Drops customer traffic; penalised and capped at 25% dropped.", requires="traffic_high",
                           safety={"drop_share": 0.25}))
    c.append(Candidate("Network remediation (loss→0.2%)", "network", {"packet_loss": 0.2}, 5.0,
                       "Removes retransmission/timeout effects.", "Requires packet-loss evidence in telemetry.", requires="loss_high"))
    c.append(Candidate("Pool x2 + scale x1.5 (combo)", "combo", {"db_pool": 2.0, "capacity": 1.5}, 1.0 + 4.0,
                       "Contention relief plus extra CPU headroom.", "Two changes at once: roll out and monitor separately.",
                       requires="db_slow", safety={"db_pool": 2.5, "capacity": 4.0}))
    return c


CUSTOMER_PENALTY_PER_DROP_SHARE = 40.0   # illustrative CU per 100% traffic dropped
