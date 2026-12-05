"""Synthetic ShopSphere telemetry generator with known ground-truth causes."""
from __future__ import annotations
import numpy as np, pandas as pd
from config import EPISODE_LEN, INCIDENT_START, SEED
from digital_twin.structural_model import Episode, simulate, to_frame


def _ramp(T, start, rise, dur, amp):
    x = np.zeros(T)
    for t in range(T):
        if start <= t < start + dur:
            x[t] = amp * min(1.0, (t - start + 1) / rise)
    return x


def make_episode(scenario: str = "db_latency", seed: int = SEED, T: int = EPISODE_LEN,
                 start: int = INCIDENT_START) -> Episode:
    rng = np.random.default_rng(seed)
    ar = np.zeros(T)
    for t in range(1, T):
        ar[t] = 0.7 * ar[t - 1] + rng.normal(0, 10)
    req = 200 + ar
    loss = np.clip(0.2 + rng.normal(0, 0.04, T), 0.0, None)
    shock = np.zeros(T)
    dur = int(rng.integers(40, 60))
    if scenario == "db_latency":
        shock = _ramp(T, start, 5, dur, rng.uniform(750, 1000))
    elif scenario == "traffic_surge":
        req = req + _ramp(T, start, 5, dur, rng.uniform(1200, 1800))
    elif scenario == "packet_loss":
        loss = loss + _ramp(T, start, 3, dur, rng.uniform(8, 14))
    elif scenario != "normal":
        raise ValueError(scenario)
    exog = dict(request_rate=req, packet_loss=loss, capacity=np.ones(T), db_pool=np.ones(T), db_shock=shock)
    root = {"db_latency": "db_latency", "traffic_surge": "request_rate", "packet_loss": "packet_loss", "normal": "none"}[scenario]
    return Episode(exog=exog, noise=rng.standard_normal((T, 8)), scenario=scenario, root_cause=root,
                   meta=dict(seed=seed, start=start, duration=dur))


def generate_dataset(n_episodes: int = 24, seed: int = SEED, scenarios=("db_latency", "traffic_surge", "packet_loss", "normal")):
    """Returns list of (Episode, DataFrame). Episodes cycle through scenarios, each with a fresh seed."""
    out = []
    for i in range(n_episodes):
        sc = scenarios[i % len(scenarios)]
        ep = make_episode(sc, seed=seed * 1000 + i)
        df = to_frame(simulate(ep))
        df["episode"], df["scenario"] = i, sc
        out.append((ep, df))
    return out


def save_dataset(path="data/simulated/telemetry.csv", **kw):
    eps = generate_dataset(**kw)
    full = pd.concat([d for _, d in eps])
    full.to_csv(path)
    return full


if __name__ == "__main__":
    f = save_dataset()
    print(f.groupby("scenario")[["db_latency", "api_latency", "cpu", "failure"]].max())
