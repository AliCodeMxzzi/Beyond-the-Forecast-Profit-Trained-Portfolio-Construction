"""Monthly Ledoit-Wolf covariance (scaled-identity target, uncentered) and rolling betas.

Point-in-time: the covariance used for every trade in month M is built from the 252 rows ending on
the last trading row before the first trading row of M. Betas at row t use rows t-251..t and are
first used for the trade at t+1.
"""
from __future__ import annotations
import numpy as np


def lw_identity(X):
    """X: (T,N) returns, not demeaned. Returns (Sigma, weight_on_sample)."""
    T, N = X.shape
    S = X.T @ X / T
    m = np.trace(S) / N
    d2 = ((S - m * np.eye(N)) ** 2).sum() / N
    b2bar = ((np.einsum("ti,ti->t", X, X) ** 2).sum() - T * (S ** 2).sum()) / (T * T) / N
    b2 = min(max(b2bar, 0.0), d2)
    w_sample = 1.0 - b2 / d2 if d2 > 0 else 0.0
    w_sample = max(w_sample, 0.0)
    return w_sample * S + (1 - w_sample) * m * np.eye(N), w_sample


def monthly_covariances(panel, t_start, t_end, window=252):
    """Returns dict month_first_row -> (names_idx, Sigma), and list of shrink weights."""
    dates = panel.dates
    out, shrink = {}, []
    months = dates.to_period("M")
    t = t_start
    while t < t_end:
        m = months[t]
        first = t
        while first > 0 and months[first - 1] == m:
            first -= 1
        last_row = first - 1  # last trading row before month start
        names = np.where(panel.active[last_row])[0]
        X = panel.ret[last_row - window + 1:last_row + 1][:, names]
        S, w = lw_identity(X)
        # diagonal fallback for names outside the active set (inactive names still held)
        full_var = (panel.ret[last_row - window + 1:last_row + 1] ** 2).mean(0)
        mtarget = np.trace(X.T @ X / window) / len(names)
        out[first] = dict(names=names, Sigma=S, var_fallback=w * full_var + (1 - w) * mtarget)
        shrink.append(w)
        while t < t_end and months[t] == m:
            t += 1
    return out, np.array(shrink)


def cov_for_day(covs, t, idx):
    """Covariance sub-matrix for stock indices `idx` on decision row t."""
    key = max(k for k in covs if k <= t)
    c = covs[key]
    pos = {s: i for i, s in enumerate(c["names"])}
    inn = np.array([s in pos for s in idx])
    S = np.diag(c["var_fallback"][idx]).astype(float)
    ii = np.array([pos[s] for s in idx[inn]], dtype=int)
    if len(ii):
        S[np.ix_(inn, inn)] = c["Sigma"][np.ix_(ii, ii)]
    return S


def rolling_beta(panel, window=252, min_obs=60):
    """beta[t] = 252-row regression slope through row t on lag-cap-weighted active market return."""
    R = panel.ret
    capl = np.nan_to_num(np.vstack([np.full((1, R.shape[1]), np.nan), panel.cap[:-1]]))
    actl = np.vstack([np.zeros((1, R.shape[1]), bool), panel.active[:-1]])
    wts = capl * actl
    mkt = (wts * R).sum(1) / np.maximum(wts.sum(1), 1e-12)
    T, n = R.shape
    beta = np.ones((T, n))
    cs_m = np.cumsum(np.r_[0, mkt]); cs_mm = np.cumsum(np.r_[0, mkt * mkt])
    cs_r = np.vstack([np.zeros(n), np.cumsum(R, 0)])
    cs_rm = np.vstack([np.zeros(n), np.cumsum(R * mkt[:, None], 0)])
    for t in range(T):
        a = max(0, t - window + 1); k = t + 1 - a
        if k < min_obs:
            continue
        sm = cs_m[t + 1] - cs_m[a]; smm = cs_mm[t + 1] - cs_mm[a]
        sr = cs_r[t + 1] - cs_r[a]; srm = cs_rm[t + 1] - cs_rm[a]
        var = smm / k - (sm / k) ** 2
        if var > 0:
            beta[t] = (srm / k - sm / k * sr / k) / var
    return beta, mkt
