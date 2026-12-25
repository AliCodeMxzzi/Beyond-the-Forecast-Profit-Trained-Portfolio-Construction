# Methodology notes

## Backtest conventions (identical to our Problem Set 3 submission)

- **Optimizer.** Each day we solve max α′x − λτ′|x − w| − μx′Σx with cvxopt. λ = 1000 every day. μ is the per-date value from the calibration file; its one missing date, 2025-07-29, carries the previous value forward. Units are €100M.
- **Constraints.**
  - Beta neutrality.
  - Per-name trade cap θ = min(1% of the 21-day average traded value known at t−1, €150K).
  - Position cap €1.25M, with the Lecture 6 dynamic band for inherited breaches.
  - Turnover ≤ €15M per day.
  - Industry net ±€300K and country (listing venue) net ±€100K.
  - Names that left the universe can only be reduced.
  - If the hard group limits are infeasible on a day, the solver first relaxes them dynamically, then drops them.
- **Timing.** The trade on day t uses alphas, costs, betas and the universe known at the close of t−1. The covariance for month M uses the 252 rows ending before the first trading day of M.
- **Accounting.**
  - Positions: W_t = W_{t−1}(1 + r_t) + trade_t.
  - P&L: pnl_t = W_{t−1}·r_t − |trade_t|·tcost_{t−1}, with costs forward-filled.
- **Returns.** Returns are `tri`, clipped at ±50%; a missing return counts as 0.
  - The clip removes two vendor artefacts in the data: Atos in Nov–Dec 2024 (an unadjusted reverse split, +8,528% in one day) and EMEIS in Nov 2023.
  - On genuine large moves the clip slightly *understates* the profit-trained book's P&L (by €0.11M over 2022–26, €0 in the test year).
- **Delistings.** Twenty-one delisted names, mostly takeovers, have no settlement price in the data. Positions in them stay at the last price (about 1.6% of the book in the test year).
- **Book values.** In all reported backtests, book values enter four months after fiscal year-end, the EU publication deadline for annual reports. The official file stamps each fiscal year's book-to-market on the fiscal year-end date. The factor attribution builds its value factor with the same lag.

## Splits

| Split | Dates | Use |
|---|---|---|
| Train | 2022-01-03 – 2024-06-28 | fitting |
| Validation | 2024-07-01 – 2025-06-30 | model choice |
| Test (locked) | 2025-07-01 – 2026-07-31 | final evaluation |

Return labels for M1 are purged at the train boundary. The test year could not be backtested without an explicit `UNLOCK_TEST=1`. All eight models were frozen (`FROZEN_SPECS.md`, sha256 in `results/frozen/manifest.json`) before the test year was first run.

## Models

| Model | Definition |
|---|---|
| M0 | Problem Set 3 baseline: 50/25/15/10 blend of reversal, revisions, value and momentum. |
| Value-tilted blend | Fixed 15/5/50/30 weights on the same four alphas, the second prescribed blend in Problem Set 3. |
| M1 | Pooled ridge regression of the 21-day forward return (from t+2) on the 4 alphas, or on 11 features. Horizon and penalty chosen by validation IC. |
| **M3** | α_t = e^s · cs_norm(Σ_k w_k f_{k,t}) on the four alphas. (w, s) maximize the annual net P&L minus ½ its variance (€M) over the training split, computed through a differentiable unrolled version of the optimizer. That version runs 40 proximal-gradient iterations with the full monthly covariance; at 60 iterations its daily P&L correlates 0.97 with cvxopt. Nelder–Mead search, 150 evaluations, started from the Problem Set 3 weights. |
| M4 crowding | M3, with the scale also driven by a crowding gauge (63-day average pairwise correlation of industry-demeaned returns among the extreme value and momentum deciles) and 21-day market volatility. Z-scores use training moments. |
| M4 raw | The same objective on raw observations: return blocks over 1, 2–5, 6–21, 22–63, 64–126 and 127–252 days, log book-to-market, 45-day sum of recommendation changes, volume surprise and log cost. |
| M4 raw, capital target | M4 raw with a penalty pulling the average gross book toward €77M during training. |

## Robustness facts referenced in the write-up

- **Starting point.** M3's learned weights barely depend on where the search starts. From the Problem Set 3 weights, from equal weights and from the 15/5/50/30 blend, normalized (rev, rec, val, mom) come out as (.33, −.11, .65, .68), (.30, −.11, .60, .74) and (.29, −.10, .63, .72).
- **The 15/5/50/30 blend was known in advance.** Its full-sample results were known from Problem Set 3 before our split was fixed. M3 learns the same weights whether it starts from the Problem Set 3 weights, the 15/5/50/30 blend or equal weights.
- **Planted-signal tests** (`train_policy.py --synth`):
  - A synthetic one-day signal with IC 0.05 is ignored when costs are on (its edge is below the round-trip cost).
  - The same signal is adopted when costs are off.
  - A signal with IC 0.10 is adopted with costs on.
- **The training replica is optimistic.** It typically shows a higher Sharpe than the exact optimizer, which is why every reported number comes from the exact cvxopt backtest.

## Statistics

- **Sharpe differences:** 21-day moving-block bootstrap with 5,000 draws, `src/analysis.py`.
- **Deflated Sharpe ratio** (Bailey & López de Prado): computed over the eight models evaluated on the test year.
- **Factor attribution:** OLS of daily P&L (% of average book) on panel-built MKT, SMB, HML, MOM, REV and LOWVOL factors, with Newey–West t-statistics.

## Audit summary (`audit/`)

- **Look-ahead, our pipeline: pass.**
  - Randomising every input after a cutoff leaves every earlier alpha, beta, covariance and exact-optimizer trade unchanged, at four cutoffs.
  - Two benign flags:
    - Cost cells filled with a sample median occur only on names outside the universe the day before, and no trade ever happens at them.
    - The crowding model's training-period z-score moments are fitted parameters.
- **Problem Set 3 alphas: pass.** No next-day information.
- **Accounting: pass.** P&L equals gross minus cost exactly. Costs and gross P&L recompute to within cents, and Sharpe and book recompute exactly.
- **Constraints:**
  - M3, the 15/5/50/30 blend and both M1 models never break a hard limit over 2022–26.
  - The baseline and two M4 variants use the documented group-limit fallback on a few days.
- **Frozen hashes: pass.** The first access to the test year was logged after the freeze.
