"""Collect exact-backtest results into a comparison table (results/summary_dev.csv)."""
import json, glob, os, pandas as pd
rows = []
for f in sorted(glob.glob("results/runs/*.json")):
    M = json.load(open(f)); rid = os.path.basename(f)[:-5]
    for seg in ("train", "valid", "test", "full"):
        if seg in M:
            r = {"id": rid, "seg": seg}; r.update({k: M[seg][k] for k in ("sharpe", "sharpe_gross", "pnl_total_M", "ann_vol_M", "cost_total_M", "book_M", "trade_M", "deepest_dd_M", "longest_dd")})
            rows.append(r)
df = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(df.round(3).to_string(index=False))
df.to_csv("results/summary_dev.csv", index=False)
