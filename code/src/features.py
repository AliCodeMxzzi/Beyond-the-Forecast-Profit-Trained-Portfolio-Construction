"""Point-in-time feature panel. Feature row t uses data through close t only; it is used for trade t+1.

Features are cross-sectionally demeaned/standardized/winsorized (+/-3, 3 passes) over active names,
exactly the HW3 contract. No feature is included because 'the literature says so': each must earn
its place via the training objective (weights can go to ~0).
"""
from __future__ import annotations
import numpy as np


def cs_norm(A, active, passes=3, clip=3.0):
    A = np.array(A, float)
    out = np.zeros_like(A)
    for t in range(A.shape[0]):
        m = active[t] & np.isfinite(A[t])
        if m.sum() < 10:
            continue
        v = A[t, m]
        for _ in range(passes):
            v = v - v.mean(); s = v.std()
            if s == 0:
                break
            v = np.clip(v / s, -clip, clip)
        out[t, m] = v
    return out


def demean_groups(A, codes, active):
    out = A.copy()
    for t in range(A.shape[0]):
        m = active[t]
        for g in np.unique(codes[m]):
            gi = m & (codes == g)
            out[t, gi] = A[t, gi] - A[t, gi].mean()
    return out


def rolling_sum(X, k):
    c = np.cumsum(np.vstack([np.zeros((1, X.shape[1])), X]), 0)
    out = np.full_like(X, np.nan)
    out[k - 1:] = c[k:] - c[:-k]
    return out


def build_features(panel, m0):
    R = panel.ret; act = panel.active; ind = panel.industry
    feats = {}
    # --- the four HW3 alphas, taken from the submitted baseline (audited point-in-time)
    for k in ("alpharev", "alpharec", "alphaval", "alphamom"):
        feats[k[5:]] = np.nan_to_num(m0[k])
    # --- raw market observations
    r1 = -R
    r5 = -rolling_sum(R, 5)
    feats["rev1_ind"] = cs_norm(demean_groups(r1, ind, act), act)          # 1-day industry-relative reversal
    feats["rev5_ind"] = cs_norm(demean_groups(r5, ind, act), act)          # 5-day industry-relative reversal
    # industry return over 5 days (cross-stock propagation / industry momentum)
    ir = np.zeros_like(R)
    for t in range(R.shape[0]):
        m = act[t]
        for g in np.unique(ind[m]):
            gi = m & (ind == g)
            ir[t, gi] = R[t, gi].mean()
    feats["ind_mom5"] = cs_norm(rolling_sum(ir, 5), act)
    lv = np.log(np.maximum(np.nan_to_num(panel.volume), 1.0))
    lv_avg = rolling_sum(lv, 21) / 21
    vsurp = lv - lv_avg
    feats["vol_surprise"] = cs_norm(vsurp, act)
    # reversal conditional on volume (low-volume moves revert; Campbell-Grossman-Wang)
    feats["rev5_x_lowvol"] = cs_norm(feats["rev5_ind"] * (-feats["vol_surprise"]), act)
    vol21 = np.sqrt(rolling_sum(R * R, 21) / 21)
    feats["lowvol"] = cs_norm(-vol21, act)
    tc_known = np.vstack([panel.tcost_exec[1:], panel.tcost_exec[-1:]])  # tcost observed at close t
    feats["cheap_to_trade"] = cs_norm(-np.log(tc_known), act)
    names = list(feats)
    F = np.stack([feats[k] for k in names], -1)  # (T,n,K)
    return F, names


def build_raw2(panel):
    """Raw observations with enough history to reconstruct the academic signals linearly, but no academic
    formulas: return blocks ending at close t over [1],[2-5],[6-21],[22-63],[64-126],[127-252] days;
    raw mtbv level (log); raw 45-day sum of recommendation changes; log cap; 21d vol; volume surprise; cost."""
    R = panel.ret; act = panel.active
    c = np.vstack([np.zeros((1, R.shape[1])), np.cumsum(R, 0)])
    T = R.shape[0]
    def block(lo, hi):  # sum of returns over rows t-hi+1 .. t-lo+1 (lo=1 -> includes row t)
        out = np.full(R.shape, np.nan)
        for t in range(hi - 1, T):
            out[t] = c[t - lo + 2] - c[t - hi + 1]
        return out
    feats = {}
    for lo, hi in ((1, 1), (2, 5), (6, 21), (22, 63), (64, 126), (127, 252)):
        feats[f"ret_{lo}_{hi}"] = cs_norm(block(lo, hi), act)
    feats["log_mtbv"] = cs_norm(np.log(np.maximum(np.nan_to_num(panel.mtbv, nan=np.nan), 1e-3)), act)
    feats["rec_sum45"] = cs_norm(rolling_sum(np.nan_to_num(panel.rec), 45), act)
    feats["log_cap"] = cs_norm(np.log(np.maximum(np.nan_to_num(panel.cap), 1.0)), act)
    feats["vol21"] = cs_norm(np.sqrt(rolling_sum(R * R, 21) / 21), act)
    lv = np.log(np.maximum(np.nan_to_num(panel.volume), 1.0))
    feats["vol_surprise"] = cs_norm(lv - rolling_sum(lv, 21) / 21, act)
    tc_known = np.vstack([panel.tcost_exec[1:], panel.tcost_exec[-1:]])
    feats["log_tcost"] = cs_norm(np.log(tc_known), act)
    names = list(feats)
    return np.stack([feats[k] for k in names], -1).astype(np.float32), names
