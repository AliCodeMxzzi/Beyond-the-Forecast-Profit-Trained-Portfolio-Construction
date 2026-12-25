"""Exact constrained backtest (cvxopt QP) and performance metrics.

Timing: alpha row t-1 (close t-1) -> trade executed on row t. Costs tcost[t-1] ffilled.
Accounting (identical to M0): W_t = W_{t-1}(1+r_t) + trade_t;  pnl_t = W_{t-1}.r_t - |trade_t|.tc_t.
The locked test period cannot be run unless the environment variable UNLOCK_TEST=1 is set.
"""
from __future__ import annotations
import os, time
import numpy as np
import pandas as pd
from .data import UNIT, split_rows
from .qp import solve_day
from .risk import cov_for_day


def guard_lock(panel, t_end):
    test_start, _ = split_rows(panel.dates, "test")
    if t_end > test_start and os.environ.get("UNLOCK_TEST") != "1":
        raise PermissionError("Locked test period requested without UNLOCK_TEST=1")


def run_qp(panel, alpha, t_start, t_end, covs, beta, scale=1.0, W0=None, turn=0.15, verbose=False,
           alpha_fn=None, tau_mult=None):
    """alpha: (T,n) score known at close of each row. scale: scalar or (T,) multiplier on alpha.
    alpha_fn(t, w_eur) optional: inventory-aware alpha (returns n-vector) for trade on row t."""
    guard_lock(panel, t_end)
    T, n = panel.ret.shape
    W = np.zeros((T, n)); trade = np.zeros((T, n))
    prev = np.zeros(n) if W0 is None else W0.copy()
    pnl = np.zeros(T); gross = np.zeros(T); cost = np.zeros(T)
    status = {}
    sc = np.broadcast_to(np.asarray(scale, float), (T,)) if np.ndim(scale) else np.full(T, float(scale))
    t_clock = time.time()
    for t in range(t_start, t_end):
        r = panel.ret[t]
        act = panel.active[t - 1]
        idx = np.where(act | (np.abs(prev) > 1e-6))[0]
        w = prev[idx] / UNIT
        a = (alpha_fn(t, prev)[idx] if alpha_fn is not None else np.nan_to_num(alpha[t - 1, idx])) * sc[t]
        a = np.where(act[idx], a, 0.0)
        Sig = cov_for_day(covs, t, idx)
        tau_pen = panel.tcost_exec[t, idx] * (1.0 if tau_mult is None else tau_mult[t - 1, idx])
        x, st, nbad = solve_day(a, w, tau_pen, panel.theta[t, idx] / UNIT, act[idx],
                                beta[t - 1, idx], Sig, panel.mu[t], panel.lam,
                                panel.industry[idx], panel.country[idx], turn=turn)
        status[st] = status.get(st, 0) + 1
        tr = np.zeros(n); tr[idx] = (x - w) * UNIT
        tr[np.abs(tr) < 1e-2] = 0.0
        gross[t] = prev @ r
        cost[t] = np.abs(tr) @ panel.tcost_exec[t]
        pnl[t] = gross[t] - cost[t]
        W[t] = prev * (1 + r) + tr
        trade[t] = tr
        prev = W[t]
        if verbose and (t - t_start) % 100 == 0:
            print(f"  row {t} {panel.dates[t].date()} book {np.abs(W[t]).sum()/1e6:.1f}M "
                  f"elapsed {time.time()-t_clock:.0f}s", flush=True)
    return dict(W=W, trade=trade, pnl=pnl, gross=gross, cost=cost, t_start=t_start, t_end=t_end,
                status=status, book=np.abs(W).sum(1), tradesize=np.abs(trade).sum(1))


def metrics(res, panel, a=None, b=None, beta=None, mkt=None):
    a = res["t_start"] if a is None else a
    b = res["t_end"] if b is None else b
    p = res["pnl"][a:b]; g = res["gross"][a:b]; c = res["cost"][a:b]
    ann = lambda x: x.mean() / x.std() * np.sqrt(252) if x.std() > 0 else 0.0
    cum = np.cumsum(p); hwm = np.maximum.accumulate(np.r_[0, cum])[1:]
    dd = hwm - cum
    # longest time without a new high-water mark
    longest, cur = 0, 0
    for v in dd:
        cur = cur + 1 if v > 0 else 0
        longest = max(longest, cur)
    book = res["book"][a:b]; ts = res["tradesize"][a:b]
    out = dict(sharpe=ann(p), sharpe_gross=ann(g), pnl_total_M=p.sum() / 1e6, ann_ret_M=p.mean() * 252 / 1e6,
               ann_vol_M=p.std() * np.sqrt(252) / 1e6, cost_total_M=c.sum() / 1e6,
               gross_total_M=g.sum() / 1e6, book_M=book.mean() / 1e6, trade_M=ts.mean() / 1e6,
               ret_on_book_pct=(p.sum() / max(book.mean(), 1)) * 252 / max(len(p), 1) * 100,
               deepest_dd_M=dd.max() / 1e6, longest_dd=longest, ndays=len(p),
               cost_per_gross=c.sum() / g.sum() if g.sum() > 0 else np.inf)
    if mkt is not None:
        m = mkt[a:b]
        out["beta_pnl_to_mkt_per_book"] = np.polyfit(m, p, 1)[0] / book.mean() if book.mean() > 0 else 0
    return out
