"""Data loading and point-in-time panels.

Conventions (identical to the submitted HW3 baseline, M0):
  * `tri` in the course pickle is already a daily decimal return.
  * Daily returns are clipped at +/-50% everywhere (signals, risk, P&L) and missing returns are 0.
  * Transaction cost charged on day t's trade is tcost at t-1, forward-filled (reconciles M0 P&L to 3e-10).
  * Per-name trade cap theta = min(1% of 21-day mean `volume` known at t-1, EUR 150K).
  * Industry from the official PS1 solution (static per RIC); country = listing venue from the RIC.
Everything is indexed by row t; a decision for day t may only use rows <= t-1.
"""
from __future__ import annotations
import os, pickle
from dataclasses import dataclass
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INPUT_CANDIDATES = ["hw3_input.pickle", "hw3_input (1).pickle"]
CALIB_CANDIDATES = ["calibration_parameters.csv", "calibration_parameters (1).csv"]
UNIT = 1e8  # optimizer unit: 1 = EUR 100M


def _find(cands):
    for c in cands:
        p = os.path.join(ROOT, c)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"none of {cands} found in {ROOT}")


@dataclass
class Panel:
    dates: pd.DatetimeIndex
    stocks: list
    ret: np.ndarray        # (T,n) clipped, NaN->0
    ret_raw: np.ndarray    # (T,n) raw with NaN
    price: np.ndarray
    volume: np.ndarray     # EUR traded value
    mtbv: np.ndarray
    cap: np.ndarray
    rec: np.ndarray
    tcost_exec: np.ndarray  # cost applicable to a trade on day t (=tcost[t-1] ffilled)
    active: np.ndarray     # bool (T,n), isactivenow
    theta: np.ndarray      # (T,n) max trade per name on day t, EUR
    industry: np.ndarray   # (n,) int codes
    country: np.ndarray    # (n,) int codes
    ind_names: list
    cty_names: list
    mu: np.ndarray         # (T,) calibrated mu matched on date (ffill for missing)
    lam: float


def load_panel(clip=0.5) -> Panel:
    with open(_find(INPUT_CANDIDATES), "rb") as f:
        d = pickle.load(f)
    dates = d["price"].index
    stocks = list(d["allstocks"])
    f64 = lambda k: d[k].astype(float).to_numpy()
    ret_raw = f64("tri")
    ret = np.clip(np.nan_to_num(ret_raw), -clip, clip)
    tc = d["tcost"].astype(float).shift(1).ffill().to_numpy()
    tc = np.nan_to_num(tc, nan=np.nanmedian(tc))
    vol = d["volume"].astype(float)
    adv = vol.rolling(21, min_periods=1).mean().shift(1).fillna(0).to_numpy()
    theta = np.minimum(0.01 * adv, 150_000.0)
    meta = pd.read_csv(os.path.join(ROOT, "data_meta", "stock_meta.csv")).set_index("RIC").loc[stocks]
    ind_names = sorted(meta.industry.unique()); cty_names = sorted(meta.venue.unique())
    industry = meta.industry.map({k: i for i, k in enumerate(ind_names)}).to_numpy()
    country = meta.venue.map({k: i for i, k in enumerate(cty_names)}).to_numpy()
    cal = pd.read_csv(_find(CALIB_CANDIDATES), parse_dates=["date"]).set_index("date")
    mu = cal["mu"].reindex(dates).ffill().to_numpy()
    lam = float(cal["lambda"].iloc[0])
    return Panel(dates, stocks, ret, ret_raw, f64("price"), vol.to_numpy(), f64("mtbv"), f64("cap"),
                 f64("rec"), tc, d["isactivenow"].to_numpy().astype(bool), theta, industry, country,
                 ind_names, cty_names, mu, lam)


def load_m0():
    p = os.path.join(ROOT, "materials", "hw3_b", "hw3_submission.pkl")
    with open(p, "rb") as f:
        return pickle.load(f)


# Chronological splits (fixed before any modelling; see RESEARCH_LOG.md)
SPLITS = {
    "train": ("2022-01-03", "2024-06-30"),
    "valid": ("2024-07-01", "2025-06-30"),
    "test":  ("2025-07-01", "2026-07-31"),   # LOCKED
}


def split_rows(dates, name):
    a, b = SPLITS[name]
    m = (dates >= pd.Timestamp(a)) & (dates <= pd.Timestamp(b))
    idx = np.where(m)[0]
    return int(idx[0]), int(idx[-1]) + 1
