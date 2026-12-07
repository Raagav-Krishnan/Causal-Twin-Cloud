"""Analyse ANY numeric telemetry (uploaded CSV or live samples): anomalies + candidate lagged causal edges + plain-English summary.
No ground truth exists for real data, so every edge stays a hypothesis; the ShopSphere what-if twin is NOT applied to it."""
from __future__ import annotations
import numpy as np, pandas as pd
from sklearn.ensemble import IsolationForest
from causal_engine.discovery import discover


def prepare(df: pd.DataFrame, max_cols: int = 10) -> pd.DataFrame:
    num = df.select_dtypes("number").dropna(axis=1, how="all")
    num = num.interpolate(limit_direction="both")
    num = num.loc[:, num.std() > 1e-9]
    if num.shape[1] > max_cols:                                  # keep the most variable columns (by CV)
        cv = (num.std() / (num.mean().abs() + 1e-9)).sort_values(ascending=False)
        num = num[cv.index[:max_cols]]
    return num.reset_index(drop=True)


def analyze(df: pd.DataFrame, tau_max: int = 3, alpha: float = 0.01, contamination: float = 0.05):
    num = prepare(df)
    if len(num) < 40 or num.shape[1] < 2:
        raise ValueError("Need at least 40 rows and 2 varying numeric columns.")
    iso = IsolationForest(n_estimators=200, contamination=contamination, random_state=0).fit(num)
    score = pd.Series(-iso.decision_function(num), name="anomaly_score")
    flags = pd.Series(iso.predict(num) == -1, name="anomaly")
    edges = discover([num], cols=list(num.columns), tau_max=tau_max, alpha=alpha)
    return num, flags, score, edges.sort_values("strength", key=abs, ascending=False)


def summarize(num, flags, edges, tau_unit="step") -> str:
    n = len(num)
    s = [f"I analysed {n} samples of {num.shape[1]} metrics ({', '.join(num.columns)})."]
    if flags.any():
        idx = np.flatnonzero(flags.values)
        runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
        big = max(runs, key=len)
        z = ((num.iloc[big].mean() - num.mean()) / (num.std() + 1e-9)).abs().sort_values(ascending=False)
        top = ", ".join(f"{c} ({num.iloc[big][c].mean():.1f} vs typical {num[c].mean():.1f})" for c in z.index[:2])
        s.append(f"{flags.mean():.0%} of samples look unusual; the longest unusual stretch is {tau_unit} {big[0]} to {big[-1]}, "
                 f"where the most abnormal metrics were {top}.")
    else:
        s.append("No unusual stretches were detected.")
    if len(edges):
        e = edges.head(3)
        parts = [f"{r.source} tends to change {r.lag} {tau_unit}(s) before {r.target}" for r in e.itertuples()]
        s.append("Strongest candidate time-ordered relationships: " + "; ".join(parts) + ".")
        s.append("These are statistical hypotheses from observational data (they assume no hidden confounders and roughly linear effects); "
                 "they are not proof of cause. A controlled test, such as changing one thing and watching the others, would be needed to confirm them.")
    else:
        s.append("No statistically reliable lagged relationships were found; the series may be too short or too noisy.")
    return " ".join(s)
