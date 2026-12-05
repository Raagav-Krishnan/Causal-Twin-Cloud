"""Near-term failure prediction: Random Forest on lagged telemetry (predicts failure at t+horizon)."""
from __future__ import annotations
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
from ingestion.preprocessing import lagged_features


def make_xy(frames, horizon=3):
    X, y = [], []
    for df in frames:
        f = lagged_features(df)
        lab = df["failure"].shift(-horizon)
        m = f.notna().all(axis=1) & lab.notna()
        X.append(f[m]); y.append(lab[m])
    return pd.concat(X), pd.concat(y).astype(int)


def train(train_frames, horizon=3, seed=0):
    X, y = make_xy(train_frames, horizon)
    clf = RandomForestClassifier(n_estimators=200, min_samples_leaf=3, class_weight="balanced",
                                 random_state=seed, n_jobs=-1).fit(X, y)
    clf.feature_names_ = list(X.columns)
    return clf


def evaluate(clf, test_frames, horizon=3):
    X, y = make_xy(test_frames, horizon)
    p = clf.predict_proba(X[clf.feature_names_])[:, 1]
    yhat = (p > 0.5).astype(int)
    return dict(precision=float(precision_score(y, yhat, zero_division=0)), recall=float(recall_score(y, yhat, zero_division=0)),
                f1=float(f1_score(y, yhat, zero_division=0)), roc_auc=float(roc_auc_score(y, p)) if y.nunique() > 1 else float("nan"),
                n_test=int(len(y)), positive_rate=float(y.mean()))


def predict_risk(clf, df):
    f = lagged_features(df).reindex(columns=clf.feature_names_).bfill().ffill()
    return pd.Series(clf.predict_proba(f)[:, 1], index=df.index, name="predicted_failure_risk")
