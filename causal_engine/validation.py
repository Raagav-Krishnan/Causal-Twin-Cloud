"""Graph-recovery metrics against the simulator's ground truth (cross-variable lagged edges)."""
import pandas as pd
from digital_twin.structural_model import GROUND_TRUTH_EDGES


def _set(df, collapse_lags=True):
    return {(r.source, r.target) if collapse_lags else (r.source, r.target, r.lag) for r in df.itertuples()}


def graph_metrics(discovered: pd.DataFrame, truth=GROUND_TRUTH_EDGES, collapse_lags=True):
    T = {(a, b) if collapse_lags else (a, b, l) for a, b, l in truth}
    D = _set(discovered, collapse_lags)
    tp, fp, fn = len(T & D), len(D - T), len(T - D)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return dict(tp=tp, fp=fp, fn=fn, precision=prec, recall=rec,
                f1=2 * prec * rec / (prec + rec) if prec + rec else 0.0,
                shd=fp + fn,   # edges are directed & time-ordered, so SHD = FP + FN here
                false_edges=sorted(D - T), missed_edges=sorted(T - D))
