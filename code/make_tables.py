"""Consolidated out-of-sample tables for the 8 frozen models (exact QP backtests, reported set C84_*: book-to-market lagged 4 months).
Writes results/tables/oos_tables.md plus one CSV per table. Reads only saved run files; no re-running.
usage: python make_tables.py"""
import json, os, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from src.cache import get_cache
from src.data import split_rows
from src.analysis import block_bootstrap_sharpe_diff

# Reported runs: frozen models with book-to-market entering 84 rows (4 months) after its fiscal-year-end stamp.
RID = {"M0r": "C84_M0r", "TA": "C84_TA", "M1four": "C84_M1-four", "M1all": "C84_M1-all", "M3": "C84_M3-five",
       "M4crowd": "C84_M4-crowd", "M4raw": "C84_M4-raw", "M4rawcap": "C84_M4-raw-cap"}
MODELS = [(RID["M0r"], "M0 HW3 baseline"), (RID["TA"], "Value-tilted blend (15/5/50/30)"), (RID["M1four"], "M1 ridge (4 alphas)"),
          (RID["M1all"], "M1 ridge (all feats)"), (RID["M3"], "M3 profit-trained (candidate)"),
          (RID["M4crowd"], "M4 crowding"), (RID["M4raw"], "M4 raw"), (RID["M4rawcap"], "M4 raw, EUR77M cap")]
OUT = "results/tables"; os.makedirs(OUT, exist_ok=True)
C = get_cache(); P = C["P"]; d = P.dates
seg = {s: split_rows(d, s) for s in ("train", "valid", "test")}
J = {r: json.load(open(f"results/runs/{r}.json")) for r, _ in MODELS}
E = {r: np.load(f"results/runs/{r}.npz") for r, _ in MODELS}
md = ["# Out-of-sample results (locked test 2025-07-01 to 2026-07-31, 279 days)\n",
      "All numbers: exact cvxopt QP backtest, original costs and constraints, frozen specs, single test run; book-to-market enters with a 4-month publication lag. EUR M unless noted.\n"]

def emit(title, df, fname, fmt="{:.2f}"):
    df.to_csv(f"{OUT}/{fname}.csv")
    md.append(f"\n## {title}\n\n" + df.to_markdown(floatfmt=".2f") + "\n")

# 1. headline per segment
COLS = [("sharpe", "net SR"), ("sharpe_gross", "gross SR"), ("pnl_total_M", "P&L"), ("gross_total_M", "gross P&L"),
        ("cost_total_M", "costs"), ("ann_ret_M", "ann. ret"), ("ann_vol_M", "ann. vol"), ("book_M", "book"),
        ("trade_M", "trade/day"), ("ret_on_book_pct", "ret/book %"), ("deepest_dd_M", "max DD"), ("longest_dd", "longest DD (d)")]
for s, title in (("test", "1. Locked test: headline metrics"), ("valid", "2. Validation (2024-07 to 2025-06)"),
                 ("train", "3. Train (2022-01 to 2024-06)"), ("full", "4. Full period 2022-01 to 2026-07")):
    df = pd.DataFrame({lab: {c: J[r][s][k] for k, c in COLS} for r, lab in MODELS}).T
    emit(title, df, f"metrics_{s}")

# 5. yearly calendar P&L / Sharpe
a0 = seg["train"][0]; yrs = pd.DatetimeIndex(d[a0:]).year
rows = {}
for r, lab in MODELS:
    p = pd.Series(E[r]["pnl"][a0:], index=yrs)
    g = p.groupby(level=0)
    rows[lab] = {**{f"{y} P&L": v / 1e6 for y, v in g.sum().items()}, **{f"{y} SR": v for y, v in (g.mean() / g.std() * np.sqrt(252)).items()}}
emit("5. Calendar-year net P&L and Sharpe", pd.DataFrame(rows).T, "calendar_years")

# 6. bootstrap Sharpe differences (21-day moving blocks, 5000 draws)
pairs = [(RID["M3"], RID["M0r"]), (RID["M3"], RID["M1four"]), (RID["M3"], RID["M1all"]), (RID["M3"], RID["TA"]),
         (RID["M4crowd"], RID["M3"]), (RID["M4raw"], RID["M0r"]), (RID["M4raw"], RID["M3"])]
lab = dict(MODELS); rows = []
va, vb = seg["valid"]; ta, tb = seg["test"]
for x, y in pairs:
    for nm, idx in (("test", np.r_[ta:tb]), ("valid+test", np.r_[va:tb])):
        d0, pv, ci = block_bootstrap_sharpe_diff(E[x]["pnl"][idx], E[y]["pnl"][idx])
        rows.append({"comparison": f"{lab[x]} - {lab[y]}", "sample": nm, "SR diff": d0, "p (diff<=0)": pv, "90% CI lo": ci[0], "90% CI hi": ci[1]})
emit("6. Sharpe-difference tests (block bootstrap)", pd.DataFrame(rows).set_index(["comparison", "sample"]), "bootstrap")

# 7. cost sensitivity on test (decisions fixed)
rows = {}
for r, l in MODELS:
    rows[l] = {f"costs x{k}": ((p := E[r]["gross"][ta:tb] - k * E[r]["cost"][ta:tb]).mean() / p.std() * np.sqrt(252)) for k in (0, 0.5, 1, 1.5, 2, 3)}
emit("7. Test net Sharpe vs cost multiplier (decisions held fixed)", pd.DataFrame(rows).T, "cost_sensitivity_test")

# 8. factor attribution on test
rows = {}
for r, l in MODELS:
    f = f"results/runs/{r}_attr.json"
    if not os.path.exists(f): continue
    A = json.load(open(f))["test_pnl"]
    rows[l] = {"alpha %/yr": A["alpha_ann_pct"], "alpha t": A["alpha_t"], "R2": A["r2"],
               **{f"{k} t": v[1] for k, v in A["loadings"].items()}}
emit("8. Test factor attribution (Newey-West t-stats; HML built with the same 4-month lag)", pd.DataFrame(rows).T, "attribution_test")

open(f"{OUT}/oos_tables.md", "w", encoding="utf-8").write("\n".join(md))
print("\n".join(md))
