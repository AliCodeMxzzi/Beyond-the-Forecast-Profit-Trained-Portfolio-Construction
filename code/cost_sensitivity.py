"""Transaction-cost sensitivity with decisions held fixed: net = gross - k * cost, k in {0,0.5,1,1.5,2}.
usage: python cost_sensitivity.py <run_id> [<run_id> ...] [--seg valid]"""
import sys, numpy as np, warnings; warnings.filterwarnings("ignore")
from src.cache import get_cache
from src.data import split_rows
args = [x for x in sys.argv[1:] if not x.startswith("--")]
seg = sys.argv[sys.argv.index("--seg") + 1] if "--seg" in sys.argv else "valid"
if seg in args: args.remove(seg)
P = get_cache()["P"]
a, b = split_rows(P.dates, seg) if seg != "full" else (split_rows(P.dates, "train")[0], len(P.dates))
print(f"segment {seg}: net Sharpe by cost multiplier (decisions fixed)")
print("run".ljust(22) + "".join(f"k={k:<6}" for k in (0, 0.5, 1, 1.5, 2)))
for rid in args:
    E = np.load(f"results/runs/{rid}.npz")
    srs = []
    for k in (0, 0.5, 1, 1.5, 2):
        p = E["gross"][a:b] - k * E["cost"][a:b]
        srs.append(p.mean() / p.std() * np.sqrt(252))
    print(rid.ljust(22) + "".join(f"{s:+.2f}   " for s in srs))
