import numpy as np, pandas as pd
from config import OBSERVED_VARS


def data_quality(df: pd.DataFrame) -> dict:
    """Simple coverage/missingness report shown in the Explainability tab."""
    cols = [c for c in OBSERVED_VARS if c in df.columns]
    return dict(n_rows=len(df), missing_share=float(df[cols].isna().mean().mean()),
                constant_cols=[c for c in cols if df[c].nunique() <= 1])


def clean(df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in OBSERVED_VARS if c in df.columns]
    out = df.copy()
    out[cols] = out[cols].interpolate(limit_direction="both")
    return out


def lagged_features(df: pd.DataFrame, lags=(1, 2, 3), cols=None) -> pd.DataFrame:
    cols = cols or [c for c in OBSERVED_VARS if c in df.columns]
    parts = {}
    for c in cols:
        parts[c] = df[c]
        for L in lags:
            parts[f"{c}_lag{L}"] = df[c].shift(L)
        parts[f"{c}_d1"] = df[c].diff()
    return pd.DataFrame(parts, index=df.index)
