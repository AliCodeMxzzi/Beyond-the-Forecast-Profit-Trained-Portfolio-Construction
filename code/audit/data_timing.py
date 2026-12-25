"""Audit of raw-data timing in the official PS2 pickle: book value (mtbv), recommendations (rec),
universe (isactivenow), returns vs prices, cost fills. Prints evidence; no model is touched."""
import numpy as np, pandas as pd, pickle, warnings; warnings.filterwarnings("ignore")
from src.data import _find, INPUT_CANDIDATES
d = pickle.load(open(_find(INPUT_CANDIDATES), "rb"))
print("keys:", list(d))
for k in ("price","tri","volume","mtbv","cap","rec","isactivenow","tcost"):
    v = d[k]; print(f"{k:12s} shape {v.shape} NaN% {100*np.isnan(v.astype(float).to_numpy()).mean():.1f}  first {v.index[0].date()} last {v.index[-1].date()}")
P = d["price"].astype(float); C = d["cap"].astype(float); M = d["mtbv"].astype(float)
dates = P.index
# --- 1) book value implied: B = mtbv * cap. Book changes should arrive at reporting dates, not period ends.
for lab, B in (("mtbv*cap", M * C), ("mtbv*price", M * P)):
    rel = (B / B.shift(1) - 1).abs()
    jumps = rel > 0.02
    # exclude cap-only noise: require cap (or price) itself not to move similarly? measure on days where price move small
    j = jumps.stack(); j = j[j]
    dd = pd.DatetimeIndex(j.index.get_level_values(0))
    print(f"\n[{lab}] book-value jumps >2%: {len(dd)} stock-days")
    print(" by calendar month:", dict(pd.Series(dd.month).value_counts().sort_index()))
    qe = dd.is_quarter_end | ((dd + pd.offsets.BDay(1)).is_quarter_start & ~dd.is_quarter_end)
    # day-of-quarter position
    first_bd_after_qe = np.array([ (x - (x - pd.offsets.QuarterEnd(0) if x.is_quarter_end else x - pd.offsets.QuarterEnd(1))).days for x in dd])
    print(" share within 3 cal. days after a quarter end:", round((first_bd_after_qe <= 3).mean(), 3),
          "| within 30-90 days (reporting season):", round(((first_bd_after_qe > 30) & (first_bd_after_qe <= 90)).mean(), 3))
    print(" top jump dates:", pd.Series(dd).value_counts().head(8).to_dict())
# does mtbv move like 1/price day to day (i.e., is it a daily ratio with stale book)?
lr_m = np.log(M).diff(); lr_p = np.log(P).diff()
ok = np.isfinite(lr_m) & np.isfinite(lr_p) & (lr_p.abs() > 0.005)
print("\nregress dlog(mtbv) on dlog(price):", np.polyfit(lr_p[ok].stack(), lr_m[ok].stack(), 1).round(3), "(slope -1 => daily ratio with stale book)")
# --- 2) rec
R = d["rec"].astype(float)
print("\nrec value counts (sample):", pd.Series(R.to_numpy().ravel()).value_counts().head(8).to_dict())
print("rec nonzero on weekends?", (R[R.index.dayofweek >= 5].abs().sum().sum()))
# --- 3) returns vs price
T = d["tri"].astype(float); pr = P.pct_change()
diff = (T - pr).abs()
print("\n|tri - price pct change| > 2%:", int((diff > 0.02).sum().sum()), "stock-days (dividends/corporate actions or price errors)")
print("|tri| > 50% (clipped):", int((T.abs() > 0.5).sum().sum()), " tri NaN while price present:", int((T.isna() & P.notna()).sum().sum()))
# --- 4) universe: is isactivenow a time series, and does it ever include names with no price?
A = d["isactivenow"].astype(float)
print("\nactive names per day: min/median/max", int(A.sum(1).min()), int(A.sum(1).median()), int(A.sum(1).max()),
      "| distinct daily active sets change on", int((A.diff().abs().sum(1) > 0).sum()), "days")
print("active but price NaN:", int(((A > 0) & P.isna()).sum().sum()), "| active but tri NaN:", int(((A > 0) & T.isna()).sum().sum()))
# names that leave the universe: what happens to prices after exit
ex = (A.diff() < 0).stack(); ex = ex[ex]
print("exit events:", len(ex))
tc = d["tcost"].astype(float)
print("\ntcost NaN after ffill (filled by full-sample median):", int(tc.shift(1).ffill().isna().sum().sum()), "cells; first non-NaN row", tc.notna().any(axis=1).idxmax().date())
