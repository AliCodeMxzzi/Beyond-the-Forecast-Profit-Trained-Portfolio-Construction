"""Exact constrained backtest of a saved alpha panel.
usage: python run_exact.py <exp_id> <alpha.npy | m0> [--scale S] [--period dev|full] [--desc ...]
dev = train+valid (2022-01-03..2025-06-30). full requires UNLOCK_TEST=1."""
import sys, os, json, argparse, warnings, numpy as np
warnings.filterwarnings("ignore")
os.environ.setdefault("OMP_NUM_THREADS", "1")
from src.cache import get_cache
from src.data import split_rows
from src.backtest import run_qp, metrics
from src.registry import log

ap = argparse.ArgumentParser()
ap.add_argument("id"); ap.add_argument("alpha"); ap.add_argument("--scale", default="1.0")
ap.add_argument("--period", default="dev"); ap.add_argument("--desc", default=""); ap.add_argument("--model", default="")
ap.add_argument("--turn", type=float, default=0.15); ap.add_argument("--band", default="")
A = ap.parse_args()
C = get_cache(); P = C["P"]
alpha = C["m0_alpha"] if A.alpha == "m0" else np.load(A.alpha)
scale = np.load(A.scale) if A.scale.endswith(".npy") else float(A.scale)
a, _ = split_rows(P.dates, "train"); _, vb = split_rows(P.dates, "valid")
b = vb if A.period == "dev" else len(P.dates)
res = run_qp(P, alpha, a, b, C["covs"], C["beta"], scale=scale, turn=A.turn, tau_mult=(np.load(A.band) if A.band else None), verbose=True)
segs = {"train": split_rows(P.dates, "train"), "valid": split_rows(P.dates, "valid")}
if A.period == "full": segs["test"] = split_rows(P.dates, "test"); segs["full"] = (a, b)
M = {k: metrics(res, P, s, e, mkt=C["mkt"]) for k, (s, e) in segs.items()}
M["status"] = res["status"]
np.savez_compressed(f"results/runs/{A.id}.npz", pnl=res["pnl"], gross=res["gross"], cost=res["cost"],
                    book=res["book"], tradesize=res["tradesize"], W=res["W"].astype(np.float32),
                    trade=res["trade"].astype(np.float32))
json.dump(M, open(f"results/runs/{A.id}.json", "w"), indent=1, default=float)
log(id=A.id, model=A.model, stage=A.period, description=A.desc, params={"alpha": A.alpha, "scale": A.scale, "turn": A.turn},
    metrics={k: {m: round(v, 4) for m, v in M[k].items() if m in ("sharpe", "sharpe_gross", "pnl_total_M", "book_M", "trade_M", "cost_total_M")} for k in segs})
for k in segs: print(k, {m: round(v, 3) for m, v in M[k].items()})
