"""What-if engine: abduction (frozen noise) -> action (do) -> prediction (forward simulation)."""
from __future__ import annotations
import numpy as np
from digital_twin.structural_model import Episode, simulate, to_frame


def resolve_do(ep, do):
    """Allow callables (ep -> array) so e.g. a rate limit can be min(natural_traffic, limit)."""
    return {k: (v(ep) if callable(v) else v) for k, v in (do or {}).items()}


def compare(ep: Episode, do: dict, t0: int, horizon: int = 40):
    """Deterministic counterfactual with the SAME noise: baseline vs do(). Returns two DataFrames."""
    end = min(ep.T, t0 + horizon)
    base = to_frame(simulate(ep)).iloc[:end]
    cf = to_frame(simulate(ep, do=resolve_do(ep, do), t0=t0)).iloc[:end]
    return base, cf


def monte_carlo(ep: Episode, do: dict | None, t0: int, horizon: int = 40, M: int = 300,
                jitter: float = 0.15, seed: int = 0, coef: dict | None = None):
    """Monte-Carlo outcome distribution under do(): fresh noise from t0, +/-jitter on key coefficients.
    The result is a SIMULATED risk estimate, not a calibrated real-world probability."""
    end = min(ep.T, t0 + horizon)
    rng = np.random.default_rng(seed)
    sim = simulate(ep, do=resolve_do(ep, do), t0=t0, M=M, resample_after=t0, rng=rng, coef_jitter=jitter, coef=coef)
    sl = slice(t0, end)
    fail_share = sim["failure"][sl].mean(axis=0)                 # per run
    return dict(
        fail_share=float(fail_share.mean()),
        fail_share_p10=float(np.percentile(fail_share, 10)),
        fail_share_p90=float(np.percentile(fail_share, 90)),
        p_any_failure=float((sim["failure"][sl].max(axis=0) > 0).mean()),
        mean_api_latency=float(sim["api_latency"][sl].mean()),
        min_availability=float(sim["availability"][sl].min(axis=0).mean()),
        mean_cpu=float(sim["cpu"][sl].mean()),
        peak_risk=float(sim["risk"][sl].max(axis=0).mean()),
        mean_request_rate=float(sim["request_rate"][sl].mean()),
    )
