"""Figures for the write-up (static, print). Uses the reference categorical palette in fixed order;
the baseline is drawn in neutral gray as a reference line."""
import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.cache import get_cache
from src.data import split_rows

C = get_cache(); P = C["P"]; d = P.dates
a, _ = split_rows(d, "train"); va, _ = split_rows(d, "valid"); ta, _ = split_rows(d, "test")
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
SERIES = [("C84_M3-five", "Net P&L (M3)", "#2a78d6", 2.2),
          ("C84_M1-four", "Ridge (M1)", "#eb6834", 1.6),
          ("C84_TA", "Static Blend (15/5/50/30)", "#1baf7a", 1.6),
          ("C84_M0r", "HW3 Baseline (M0)", "#8a8984", 1.6)]
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "font.family": "DejaVu Sans"})

# Fig 1: cumulative net P&L
fig, ax = plt.subplots(figsize=(7.0, 3.0), facecolor=SURF); ax.set_facecolor(SURF)
ax.axvspan(d[va], d[ta - 1], color="#f1f0ec", lw=0); ax.axvspan(d[ta], d[-1], color="#e6effa", lw=0)
ymax = 0
for rid, lab, col, lw in SERIES:
    E = np.load(f"results/runs/{rid}.npz"); cum = np.cumsum(E["pnl"][a:]) / 1e6
    ax.plot(d[a:], cum, color=col, lw=lw, label=lab, solid_capstyle="round")
    ax.annotate(f"{cum[-1]:+.1f}", (d[-1], cum[-1]), xytext=(4, 0), textcoords="offset points", va="center", color=INK, fontsize=8)
    ymax = max(ymax, cum.max())
ax.text(d[(a + va) // 2], ymax * 1.02, "train", ha="center", color=INK2, fontsize=8)
ax.text(d[(va + ta) // 2], ymax * 1.02, "validation", ha="center", color=INK2, fontsize=8)
ax.text(d[(ta + len(d)) // 2], ymax * 1.02, "locked test", ha="center", color=INK2, fontsize=8)
ax.axhline(0, color=INK2, lw=0.6)
ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.set_ylabel("cumulative net P&L (EUR M)")
ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.92), fontsize=8)
fig.tight_layout(); fig.savefig("results/fig1_cum_pnl.png", dpi=200); plt.close(fig)

# Fig 2: gross P&L, costs, net P&L by period for baseline vs profit-trained policy
segs = [("train", split_rows(d, "train")), ("validation", split_rows(d, "valid")), ("test", split_rows(d, "test"))]
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.4), facecolor=SURF, sharey=True)
for ax, (nm, (s, e)) in zip(axes, segs):
    ax.set_facecolor(SURF)
    for i, (rid, lab, col) in enumerate((("C84_M0r", "HW3 Baseline", "#8a8984"), ("C84_M3-five", "Net P&L", "#2a78d6"))):
        E = np.load(f"results/runs/{rid}.npz")
        g, c = E["gross"][s:e].sum() / 1e6, E["cost"][s:e].sum() / 1e6
        x = np.arange(3) + (i - 0.5) * 0.38
        ax.bar(x, [g, -c, g - c], width=0.36, color=col, label=lab, edgecolor=SURF, linewidth=1)
    ax.set_xticks(range(3)); ax.set_xticklabels(["gross", "costs", "net"])
    ax.axhline(0, color=INK2, lw=0.6); ax.set_title(nm, color=INK, fontsize=9)
    ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
axes[0].set_ylabel("EUR M"); axes[0].legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig("results/fig2_gross_cost_net.png", dpi=200); plt.close(fig)
print("figures written")
