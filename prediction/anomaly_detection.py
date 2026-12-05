import pandas as pd
from sklearn.ensemble import IsolationForest
from config import OBSERVED_VARS


def fit_isolation_forest(normal_frames, seed=0):
    X = pd.concat([d[OBSERVED_VARS] for d in normal_frames])
    return IsolationForest(n_estimators=200, contamination=0.02, random_state=seed).fit(X)


def anomaly_flags(model, df):
    s = model.decision_function(df[OBSERVED_VARS])
    return pd.Series(s < 0, index=df.index, name="anomaly"), pd.Series(-s, index=df.index, name="anomaly_score")
