"""Binding-constraint diagnostics from an exact backtest. usage: python constraints_report.py <run_id> [...] [--seg valid]
Planned position x_t = W_{t-1} + trade_t (what the QP chose, before the day's return drift)."""
import sys, numpy as np, warnings; warnings.filterwarnings("ignore")
from src.cache import get_cache
from src.data import split_rows
args = [x for x in sys.argv[1:] if not x.startswith("--")]
seg = sys.argv[sys.argv.index("--seg") + 1] if "--seg" in sys.argv else "valid"
if seg in args: args.remove(seg)
C = get_cache(); P = C["P"]; beta = C["beta"]
a, b = split_rows(P.dates, seg)
hdr = f"{'run':26s} {'trade@cap%':>10s} {'pos@cap%':>9s} {'turn@cap%':>9s} {'ind@lim%':>9s} {'cty@lim%':>9s} {'|beta x|/book':>13s} {'names':>6s}"
print(f"segment {seg}\n" + hdr)
for rid in args:
    E = np.load(f"results/runs/{rid}.npz"); W = E["W"].astype(float); T = E["trade"].astype(float)
    Wp = np.vstack([np.zeros((1, W.shape[1])), W[:-1]])
    X = Wp + T
    th = P.theta
    tr_m = np.abs(T[a:b]) > 1
    at_cap = (np.abs(T[a:b]) >= 0.995 * th[a:b]) & tr_m
    held = np.abs(X[a:b]) > 1e3
    pos_cap = (np.abs(X[a:b]) >= 0.995 * 1.25e6) & held
    turn = np.abs(T[a:b]).sum(1) >= 0.995 * 15e6
    ind_hits = cty_hits = 0; ind_n = cty_n = 0
    for t in range(a, b):
        for codes, lim, kind in ((P.industry, 3e5, "i"), (P.country, 1e5, "c")):
            net = np.bincount(codes, weights=X[t], minlength=codes.max() + 1)
            used = np.bincount(codes, weights=(np.abs(X[t]) > 1e3).astype(float), minlength=codes.max() + 1) > 0
            hit = (np.abs(net) >= 0.995 * lim) & used
            if kind == "i": ind_hits += hit.sum(); ind_n += used.sum()
            else: cty_hits += hit.sum(); cty_n += used.sum()
    bx = np.array([abs(beta[t - 1] @ X[t]) / max(np.abs(X[t]).sum(), 1) for t in range(a, b)])
    print(f"{rid:26s} {100*at_cap.sum()/max(tr_m.sum(),1):10.1f} {100*pos_cap.sum()/max(held.sum(),1):9.1f} {100*turn.mean():9.1f} "
          f"{100*ind_hits/max(ind_n,1):9.1f} {100*cty_hits/max(cty_n,1):9.1f} {bx.mean():13.4f} {held.sum(1).mean():6.0f}")
