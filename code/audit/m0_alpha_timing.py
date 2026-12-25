"""Timing audit of the four pickled HW3 alphas (we cannot rebuild them from perturbed data, so we test them
against the raw data): (1) reconstruction of alphaval from mtbv; (2) lead/lag cross-sectional correlation of each
alpha row t with returns at rows t-1, t, t+1, t+2. A leak of next-day information shows up as a large |corr| with
row t+1 (alpha at close t may first trade at t+1 and first earn row t+2)."""
import numpy as np, warnings; warnings.filterwarnings("ignore")
from src.data import load_panel, load_m0
from src.features import cs_norm
P = load_panel(); m0 = load_m0(); R = P.ret; act = P.active; T = R.shape[0]
def xc(A, B, rows):
    out = []
    for t in rows:
        m = act[t] & np.isfinite(A[t]) & np.isfinite(B[t]) & (A[t] != 0)
        if m.sum() > 30 and A[t, m].std() > 0 and B[t, m].std() > 0:
            out.append(np.corrcoef(A[t, m], B[t, m])[0, 1])
    return np.nanmean(out)
rows = range(345, T - 3)
val_rec = cs_norm(np.log(np.where(P.mtbv > 0, P.mtbv, np.nan)), act)
val_lvl = cs_norm(P.mtbv, act)
print("alphaval vs cs_norm(mtbv[t])     corr", round(xc(np.nan_to_num(m0["alphaval"]), val_lvl, rows), 4))
print("alphaval vs cs_norm(log mtbv[t]) corr", round(xc(np.nan_to_num(m0["alphaval"]), val_rec, rows), 4))
# does alphaval change on the stamp row itself? (Dec 31 stamp -> alpha row Dec 31 -> trade Jan 2)
ch = np.abs(np.diff(np.nan_to_num(m0["alphaval"]), axis=0)).sum(1)
top = np.argsort(ch)[-6:] + 1
print("rows where alphaval changes most:", [str(P.dates[i].date()) for i in sorted(top)])
for k in ("alpharev", "alpharec", "alphaval", "alphamom", "alphablend"):
    A = np.nan_to_num(m0[k])
    s = []
    for lag in (-1, 0, 1, 2):
        Bm = np.full_like(R, np.nan)
        if lag >= 0: Bm[:T - lag] = R[lag:]
        else: Bm[1:] = R[:-1]
        s.append(xc(A, Bm, rows))
    print(f"{k:11s} mean cs-corr with return row t-1 {s[0]:+.4f} | t {s[1]:+.4f} | t+1 {s[2]:+.4f} | t+2 {s[3]:+.4f}")
