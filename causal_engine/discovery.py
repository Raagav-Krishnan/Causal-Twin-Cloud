"""Time-series causal discovery. Primary: Tigramite PCMCI (ParCorr). Fallback: lagged-VAR OLS with FDR.
Output edges are CANDIDATE hypotheses conditional on assumptions (causal sufficiency, stationarity, linearity)."""
from __future__ import annotations
import numpy as np, pandas as pd
from scipy import stats
from config import OBSERVED_VARS, TAU_MAX


def _standardise(frames, cols):
    return [((d[cols] - d[cols].mean()) / (d[cols].std() + 1e-9)).values for d in frames]


def pcmci_discover(frames, cols=OBSERVED_VARS, tau_max=TAU_MAX, alpha=1e-6):
    """Pools several episodes as separate segments via Tigramite's multiple-dataset support."""
    from tigramite import data_processing as pp
    from tigramite.pcmci import PCMCI
    from tigramite.independence_tests.parcorr import ParCorr
    arrays = _standardise(frames, cols)
    dl = pp.DataFrame(data={i: a for i, a in enumerate(arrays)}, analysis_mode="multiple", var_names=list(cols))
    pcmci = PCMCI(dataframe=dl, cond_ind_test=ParCorr(), verbosity=0)
    res = pcmci.run_pcmci(tau_max=tau_max, pc_alpha=0.05, alpha_level=alpha)
    q = pcmci.get_corrected_pvalues(p_matrix=res["p_matrix"], tau_max=tau_max, fdr_method="fdr_bh")
    return _edges(res["val_matrix"], q, cols, tau_max, alpha, "PCMCI (Tigramite, ParCorr)")


def var_discover(frames, cols=OBSERVED_VARS, tau_max=TAU_MAX, alpha=1e-6):
    """Fallback: regress each target on all variables at lags 1..tau (Granger-style). Predictive evidence only."""
    arrays = _standardise(frames, cols)
    n = len(cols)
    val = np.zeros((n, n, tau_max + 1)); pv = np.ones((n, n, tau_max + 1))
    Xs, Ys = [], []
    for a in arrays:
        T = len(a)
        Xs.append(np.hstack([a[tau_max - L:T - L] for L in range(1, tau_max + 1)])); Ys.append(a[tau_max:])
    X, Y = np.vstack(Xs), np.vstack(Ys)
    X1 = np.hstack([X, np.ones((len(X), 1))])
    XtX_inv = np.linalg.pinv(X1.T @ X1)
    dof = len(X1) - X1.shape[1]
    for j in range(n):
        beta = XtX_inv @ X1.T @ Y[:, j]
        resid = Y[:, j] - X1 @ beta
        se = np.sqrt(np.diag(XtX_inv) * (resid @ resid) / dof)
        t = beta / se
        p = 2 * stats.t.sf(np.abs(t), dof)
        for L in range(1, tau_max + 1):
            for i in range(n):
                k = (L - 1) * n + i
                val[i, j, L], pv[i, j, L] = beta[k], p[k]
    flat = pv[:, :, 1:].ravel(); order = np.argsort(flat); m = len(flat)
    q = np.empty(m); q[order] = np.minimum.accumulate((flat[order] * m / (np.arange(m) + 1))[::-1])[::-1]
    qm = np.ones_like(pv); qm[:, :, 1:] = np.clip(q, 0, 1).reshape(n, n, tau_max)
    return _edges(val, qm, cols, tau_max, alpha, "Lagged VAR / Granger (fallback)")


def _edges(val, q, cols, tau_max, alpha, method):
    rows = []
    for i, s in enumerate(cols):
        for j, t in enumerate(cols):
            for L in range(1, tau_max + 1):
                if q[i, j, L] < alpha and not (i == j):          # cross-variable edges only
                    rows.append(dict(source=s, target=t, lag=L, strength=float(val[i, j, L]),
                                     q_value=float(q[i, j, L]), method=method, status="discovered hypothesis"))
    return pd.DataFrame(rows, columns=["source", "target", "lag", "strength", "q_value", "method", "status"])


def discover(frames, cols=OBSERVED_VARS, tau_max=TAU_MAX, alpha=1e-6, prefer="pcmci"):
    if prefer == "pcmci":
        try:
            return pcmci_discover(frames, cols, tau_max, alpha)
        except Exception as e:                                   # keep demo alive if tigramite breaks
            print("PCMCI unavailable, using VAR fallback:", repr(e)[:120])
    return var_discover(frames, cols, tau_max, alpha)
