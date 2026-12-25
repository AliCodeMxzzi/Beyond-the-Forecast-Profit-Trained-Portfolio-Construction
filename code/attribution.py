"""Factor attribution of exact-backtest P&L. usage: python attribution.py <run_id> [segments...]"""
import sys, os, pickle, json, numpy as np, warnings; warnings.filterwarnings("ignore")
from src.cache import get_cache
from src.data import split_rows
from src.analysis import factor_returns, attribution
C = get_cache(); P = C["P"]
if os.environ.get("MTBV_LAG"):
    import copy; L = int(os.environ["MTBV_LAG"]); P = copy.copy(P); M = np.full_like(P.mtbv, np.nan); M[L:] = P.mtbv[:-L]; P.mtbv = M
fp = os.environ.get("FACTORS", "results/factors.pkl")
if not os.path.exists(fp):
    pickle.dump(factor_returns(P, C["beta"]), open(fp, "wb"))
fac = pickle.load(open(fp, "rb"))
rid = sys.argv[1]; segs = sys.argv[2:] or ["train", "valid"]
E = np.load(f"results/runs/{rid}.npz")
out = {}
for s in segs:
    a, b = split_rows(P.dates, s) if s != "full" else (split_rows(P.dates, "train")[0], len(P.dates))
    book = E["book"][a:b].mean()
    for kind in ("pnl", "gross"):
        r = attribution(E[kind], fac, a, b, book)
        out[f"{s}_{kind}"] = r
        L = " ".join(f"{k}:{v[0]:+.3f}({v[1]:+.1f})" for k, v in r["loadings"].items())
        print(f"{rid} {s:5s} {kind:5s} alpha {r['alpha_ann_pct']:+.2f}%/yr t={r['alpha_t']:+.2f} R2={r['r2']:.2f} | {L}")
json.dump(out, open(f"results/runs/{rid}_attr.json", "w"), default=float, indent=1)
