"""Evaluation tooling: factor attribution, cost sensitivity, block bootstrap, deflated Sharpe."""
from __future__ import annotations
import numpy as np
from scipy import stats


def factor_returns(P, beta):
    """Daily long-short factor returns built from the panel itself (point-in-time sorts at close t-1):
    MKT (cap-weighted active), SMB (size), HML (mtbv, high book/price = cheap), MOM (12-1), REV (5-day),
    LOWVOL (21d vol). Each L/S is equal-weighted top-minus-bottom tercile of active names."""
    R = P.ret; T, n = R.shape
    capl = np.nan_to_num(P.cap)
    out = {k: np.zeros(T) for k in ("MKT", "SMB", "HML", "MOM", "REV", "LOWVOL")}
    c = np.vstack([np.zeros((1, n)), np.cumsum(R, 0)])
    vol = np.sqrt(np.vstack([np.zeros((21, n)), (c[21:] * 0)]))  # placeholder, replaced below
    sq = np.vstack([np.zeros((1, n)), np.cumsum(R * R, 0)])
    for t in range(253, T):
        m = P.active[t - 1]
        if m.sum() < 30:
            continue
        w = capl[t - 1] * m
        out["MKT"][t] = (w * R[t]).sum() / w.sum()
        sig = {"SMB": -np.log(np.maximum(capl[t - 1], 1)), "HML": np.nan_to_num(P.mtbv[t - 1]),
               "MOM": c[t - 21] - c[t - 252], "REV": -(c[t] - c[t - 5]),
               "LOWVOL": -np.sqrt((sq[t] - sq[t - 21]) / 21)}
        for k, s in sig.items():
            v = s[m]; r = R[t, m]
            lo, hi = np.quantile(v, [1 / 3, 2 / 3])
            out[k][t] = r[v >= hi].mean() - r[v <= lo].mean()
    return out


def attribution(pnl, fac, a, b, book):
    """OLS of daily P&L (as % of average book) on factor returns. Returns alpha (annualised %), t-stats, R2."""
    y = pnl[a:b] / book * 100
    keys = list(fac)
    X = np.column_stack([np.ones(b - a)] + [fac[k][a:b] * 100 for k in keys])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ coef
    # Newey-West (5 lags) standard errors
    Tn, K = X.shape
    XtXi = np.linalg.inv(X.T @ X)
    S = (X * res[:, None]).T @ (X * res[:, None])
    for L in range(1, 6):
        g = (X[L:] * res[L:, None]).T @ (X[:-L] * res[:-L, None])
        S += (1 - L / 6) * (g + g.T)
    se = np.sqrt(np.diag(XtXi @ S @ XtXi))
    r2 = 1 - res.var() / y.var()
    return dict(alpha_ann_pct=coef[0] * 252, alpha_t=coef[0] / se[0],
                loadings={k: (coef[i + 1], coef[i + 1] / se[i + 1]) for i, k in enumerate(keys)}, r2=r2)


def block_bootstrap_sharpe_diff(p1, p2, block=21, B=5000, seed=0):
    """Stationary-ish moving-block bootstrap of the Sharpe difference (paired days)."""
    rng = np.random.default_rng(seed); T = len(p1)
    sr = lambda x: x.mean() / x.std() * np.sqrt(252)
    d0 = sr(p1) - sr(p2); out = np.empty(B)
    nb = int(np.ceil(T / block))
    for i in range(B):
        st = rng.integers(0, T - block, nb)
        idx = (st[:, None] + np.arange(block)).ravel()[:T]
        out[i] = sr(p1[idx]) - sr(p2[idx])
    return d0, np.mean(out <= 0), np.percentile(out, [5, 95])


def deflated_sharpe(sr_ann, T, n_trials, sr_var_ann, skew=0.0, kurt=3.0):
    """Bailey & Lopez de Prado (2014) deflated Sharpe ratio. Inputs annualised; T daily obs."""
    sr = sr_ann / np.sqrt(252); v = sr_var_ann / 252
    emc = 0.5772156649
    sr0 = np.sqrt(v) * ((1 - emc) * stats.norm.ppf(1 - 1 / n_trials) + emc * stats.norm.ppf(1 - 1 / (n_trials * np.e)))
    z = (sr - sr0) * np.sqrt(T - 1) / np.sqrt(1 - skew * sr + (kurt - 1) / 4 * sr ** 2)
    return stats.norm.cdf(z), sr0 * np.sqrt(252)
