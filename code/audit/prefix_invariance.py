"""Prefix-invariance (no look-ahead) test of OUR pipeline.
For a cutoff row c, every raw input at rows >= c (tri, price, volume, mtbv, cap, rec, tcost, isactivenow, and the
four pickled HW3 alphas) is replaced by random garbage. Everything is rebuilt from scratch: features, raw features,
crowding state, betas, monthly covariances, all 8 frozen-model alphas, the trade cap and the cost series.
PASS requires (a) every object that a trade on row t <= c may use (rows <= c-1, covariances keyed <= c) to be
bit-identical, and (b) the exact cvxopt QP to produce identical trades on rows c-30 .. c.
mu/lambda are the professor's given per-date parameters and are not perturbed.
usage: python audit/prefix_invariance.py <cutoff-date> [...]"""
import sys, types, copy, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
import src.data as D
from src.data import load_m0, split_rows
from src.risk import rolling_beta, monthly_covariances
from src.backtest import run_qp
sys.path.insert(0, "audit"); from rebuild_alphas import build_all

RAW = pickle.load(open(D._find(D.INPUT_CANDIDATES), "rb"))
def panel_from(raw):
    orig = D.pickle; D.pickle = types.SimpleNamespace(load=lambda f: raw)
    try: return D.load_panel()
    finally: D.pickle = orig

def perturb(raw, m0, c, seed=7):
    rng = np.random.default_rng(seed); r2 = dict(raw); m2 = dict(m0)
    for k in ("tri", "price", "volume", "mtbv", "cap", "rec", "tcost"):
        X = raw[k].astype(float).copy(); v = X.to_numpy()
        v[c:] = np.abs(v[c:]) * rng.lognormal(0, 1, v[c:].shape) if k != "tri" else rng.standard_t(3, v[c:].shape) * 0.05
        if k == "rec": v[c:] = rng.integers(-3, 4, v[c:].shape)
        r2[k] = pd.DataFrame(v, index=X.index, columns=X.columns)
    A = raw["isactivenow"].copy(); a = A.to_numpy().copy(); a[c:] = rng.random(a[c:].shape) < 0.8
    r2["isactivenow"] = pd.DataFrame(a.astype(A.to_numpy().dtype), index=A.index, columns=A.columns)
    for k in ("alpharev", "alpharec", "alphaval", "alphamom"):
        x = np.array(m0[k], float).copy(); x[c:] = rng.standard_normal(x[c:].shape); m2[k] = x
    return r2, m2

def same(x, y): return np.array_equal(np.nan_to_num(np.asarray(x, float), nan=-9e99), np.nan_to_num(np.asarray(y, float), nan=-9e99))

m0 = load_m0(); P0 = panel_from(RAW); A0 = build_all(P0, m0); b0, _ = rolling_beta(P0)
ok_all = True
for cd in sys.argv[1:]:
    c = int(np.searchsorted(P0.dates, pd.Timestamp(cd)))
    r2, m2 = perturb(RAW, m0, c); P1 = panel_from(r2); A1 = build_all(P1, m2); b1, _ = rolling_beta(P1)
    print(f"\n=== cutoff row {c} ({P0.dates[c].date()}): inputs at rows >= {c} randomised ===")
    chk = {"ret/price/volume rows<c": same(P0.ret[:c], P1.ret[:c]) and same(P0.volume[:c], P1.volume[:c]),
           "tcost_exec rows<=c": same(P0.tcost_exec[:c + 1], P1.tcost_exec[:c + 1]),
           "trade cap theta rows<=c": same(P0.theta[:c + 1], P1.theta[:c + 1]),
           "beta rows<c": same(b0[:c], b1[:c])}
    for k in A0: chk[f"alpha {k} rows<c"] = same(A0[k][:c], A1[k][:c])
    t0 = 345; c0, _ = monthly_covariances(P0, t0, c + 1); c1, _ = monthly_covariances(P1, t0, c + 1)
    chk["covariances (months starting <=c)"] = all(same(c0[k]["Sigma"], c1[k]["Sigma"]) and same(c0[k]["names"], c1[k]["names"]) for k in c0)
    for k, v in chk.items():
        print(f"  {'PASS' if v else 'FAIL'}  {k}"); ok_all &= v
        if not v and k.startswith("alpha"):
            m = k.split()[1]; d = np.abs(np.nan_to_num(A0[m][:c]) - np.nan_to_num(A1[m][:c])).max(1); bad = np.where(d > 0)[0]
            print(f"        first differing row {bad[0]} ({P0.dates[bad[0]].date()}), rows affected {len(bad)}, max|diff| {d.max():.3g}")
    # exact QP: rows c-30..c from the frozen M3 holdings, original vs perturbed universe
    E = np.load("results/runs/T05_M3five.npz"); s = c - 30
    import os; os.environ["UNLOCK_TEST"] = "1"
    R0 = run_qp(P0, A0["M3-five"], s, c + 1, c0, b0, W0=E["W"][s - 1].astype(float))
    R1 = run_qp(P1, A1["M3-five"], s, c + 1, c1, b1, W0=E["W"][s - 1].astype(float))
    qp_same = same(R0["trade"][s:c + 1], R1["trade"][s:c + 1])
    print(f"  {'PASS' if qp_same else 'FAIL'}  exact QP trades rows {s}..{c} identical (max|diff| EUR {np.abs(R0['trade'][s:c+1]-R1['trade'][s:c+1]).max():.3g})")
    print(f"  info: reproduces frozen T05 trades on these rows to max|diff| EUR {np.abs(R0['trade'][s:c+1]-E['trade'][s:c+1]).max():.3g}")
    ok_all &= qp_same
print("\nOVERALL:", "PASS" if ok_all else "FAIL (see above)")
