"""Backtest integrity checks on the 8 locked test runs (T01..T08)."""
import json, hashlib, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from src.cache import get_cache
from src.data import split_rows
C = get_cache(); P = C["P"]; beta = C["beta"]; d = P.dates
a, _ = split_rows(d, "train"); ta, tb = split_rows(d, "test")
RUNS = ["T01_M0r", "T02_TA", "T03_M1four", "T04_M1all", "T05_M3five", "T06_M4crowd", "T07_M4raw", "T08_M4rawcap"]
print("1) accounting reconciliation (rows t0..end)")
for r in RUNS:
    E = np.load(f"results/runs/{r}.npz"); W = E["W"].astype(float); T = E["trade"].astype(float)
    Wp = np.vstack([np.zeros((1, W.shape[1])), W[:-1]])
    g = (Wp * P.ret).sum(1); c = (np.abs(T) * P.tcost_exec).sum(1)
    rec_W = np.abs(Wp[a:] * (1 + P.ret[a:]) + T[a:] - W[a:]).max()
    J = json.load(open(f"results/runs/{r}.json"))["test"]; p = E["pnl"][ta:tb]
    sr = p.mean() / p.std() * np.sqrt(252)
    print(f"  {r:13s} |gross-recalc| {np.abs(g[a:]-E['gross'][a:]).max():.1e}  |cost-recalc| {np.abs(c[a:]-E['cost'][a:]).max():.1e}  "
          f"|pnl-(gross-cost)| {np.abs(E['pnl'][a:]-(E['gross'][a:]-E['cost'][a:])).max():.1e}  |W recursion| {rec_W:.1e} (float32 storage)  "
          f"SR recalc {sr:.4f} vs json {J['sharpe']:.4f}  book recalc {np.abs(W[ta:tb]).sum(1).mean()/1e6:.2f} vs {J['book_M']:.2f}")
print("\n2) hard constraints on planned positions x = W_{t-1} + trade_t, test rows (violations / checks)")
for r in RUNS:
    E = np.load(f"results/runs/{r}.npz"); W = E["W"].astype(float); T = E["trade"].astype(float)
    Wp = np.vstack([np.zeros((1, W.shape[1])), W[:-1]]); X = Wp + T
    tv = (np.abs(T[ta:tb]) > P.theta[ta:tb] * 1.001 + 1).sum()
    turn = (np.abs(T[ta:tb]).sum(1) > 15e6 * 1.001).sum()
    pos_new = ((np.abs(X[ta:tb]) > 1.25e6 * 1.001) & (np.abs(X[ta:tb]) > np.abs(Wp[ta:tb]) + 1)).sum()   # breach created/increased by a trade
    inact = ((~P.active[ta - 1:tb - 1]) & (np.abs(X[ta:tb]) > np.abs(Wp[ta:tb]) + 1)).sum()
    ind = cty = 0
    for t in range(ta, tb):
        ind += (np.abs(np.bincount(P.industry, X[t], P.industry.max() + 1)) > 3e5 * 1.001 + 1).sum()
        cty += (np.abs(np.bincount(P.country, X[t], P.country.max() + 1)) > 1e5 * 1.001 + 1).sum()
    bx = max(abs(beta[t - 1] @ X[t]) for t in range(ta, tb))
    print(f"  {r:13s} trade>theta {tv}  turnover>15M {turn}  position cap breach increased by trade {pos_new}  "
          f"inactive name increased {inact}  industry>0.3M {ind}  country>0.1M {cty}  max|beta'x| EUR {bx:,.0f}")
print("\n3) frozen hashes")
for m in json.load(open("results/frozen/manifest.json")):
    f = m.get("alpha_frozen", "")
    if f.endswith(".npy"):
        h = hashlib.sha256(open(f, "rb").read()).hexdigest()
        print(f"  {m['name']:20s} {'PASS' if h == m['sha256'] else 'FAIL'}")
print("\n4) registry: first time any run touched the test period")
R = pd.read_csv("experiments/registry.csv")
full = R[R["stage"].astype(str).str.contains("full")]
print(full[["id", "time", "stage"]].head(12).to_string(index=False))
