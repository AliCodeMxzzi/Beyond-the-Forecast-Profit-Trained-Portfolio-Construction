"""Does any P&L come from data problems? (a) returns clipped at +/-50%, (b) held names with missing return
(treated as 0: frozen marks), (c) days where tri and price disagree by >20% (possible data error)."""
import numpy as np, warnings; warnings.filterwarnings("ignore")
from src.cache import get_cache
from src.data import split_rows
C = get_cache(); P = C["P"]; d = P.dates
a, _ = split_rows(d, "train"); ta, tb = split_rows(d, "test")
raw = P.ret_raw; pr = np.vstack([np.full((1, raw.shape[1]), np.nan), P.price[1:] / P.price[:-1] - 1])
clip = np.isfinite(raw) & (np.abs(raw) > 0.5); miss = ~np.isfinite(raw); bad = np.isfinite(raw) & np.isfinite(pr) & (np.abs(raw - pr) > 0.2)
for r in ["T01_M0r", "T02_TA", "T03_M1four", "T05_M3five", "T06_M4crowd", "T07_M4raw"]:
    E = np.load(f"results/runs/{r}.npz"); W = E["W"].astype(float); Wp = np.vstack([np.zeros((1, W.shape[1])), W[:-1]])
    for nm, (s, e) in (("full", (a, len(d))), ("test", (ta, tb))):
        held = np.abs(Wp[s:e]) > 1e3
        pc = (Wp[s:e] * (P.ret[s:e]))[clip[s:e] & held].sum(); pu = (Wp[s:e] * np.nan_to_num(raw[s:e]))[clip[s:e] & held].sum()
        pb = (Wp[s:e] * P.ret[s:e])[bad[s:e] & held].sum()
        tot = E["pnl"][s:e].sum()
        print(f"{r:12s} {nm:4s} net P&L {tot/1e6:+6.2f}M | clipped-return days held {int((clip[s:e]&held).sum()):3d}: P&L booked {pc/1e6:+.3f}M (unclipped would be {pu/1e6:+.3f}M) "
              f"| missing-return held stock-days {int((miss[s:e]&held).sum()):5d}, avg |pos| EUR {np.abs(Wp[s:e])[miss[s:e]&held].mean() if (miss[s:e]&held).any() else 0:,.0f} "
              f"| tri-vs-price >20% days held {int((bad[s:e]&held).sum())}: P&L {pb/1e6:+.3f}M")
