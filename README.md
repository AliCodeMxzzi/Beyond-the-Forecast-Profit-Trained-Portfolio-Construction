# Beyond the Forecast: Profit-Trained Portfolio Construction

A stock signal can forecast returns and still lose money once trading costs are paid. This project starts from a European long-short equity portfolio with that problem and changes one thing: how its four signals (reversal, analyst revisions, value and momentum) are combined. Instead of fixing the weights by hand or fitting them to forecast returns, it **learns them by maximizing net profit after costs, minus half its variance**.

The signals, risk model, optimizer, cost model and position limits stay the same. Group project for the UCLA Anderson MFE course Statistical Arbitrage (MGMTMFE 431-3), Fall 2026.

**[Report (PDF, 3 pages)](Report.pdf) · [Slides (PDF)](Slides.pdf) · [Methodology notes](code/METHODOLOGY.md)**

## Results

Test year, July 2025 to July 2026, after modeled trading costs (EUR million):

| Strategy | Net P&L | Sharpe | Costs | Trading per day | Max drawdown |
|---|---:|---:|---:|---:|---:|
| **Profit-trained (Net P&L)** | **3.21** | **1.64** | 0.30 | 1.54 | 0.94 |
| Static blend, 15/5/50/30 | 2.86 | 1.60 | 0.16 | 0.82 | 0.77 |
| Ridge return forecast | 2.60 | 1.42 | 0.23 | 1.24 | 1.40 |
| Original portfolio, 50/25/15/10 | -0.35 | -0.16 | 1.06 | 5.39 | 1.71 |

Weights are in the order reversal / revisions / value / momentum. All eight tested models are in the [full results tables](code/results/tables/oos_tables.md); one that also adapts to crowding had a slightly higher Sharpe ratio (1.68) but earned only 1.78.

![Cumulative net P&L](code/results/fig1_cum_pnl.png)

- **What it learned:** hold signals that last. Reversal, which decays within days, falls from 50% to 19% of the blend; value and momentum rise to 37% and 38%.
- **Less trading, more profit:** daily trading falls by 71%. The learned weights alone recover about 94% of the improvement.
- **Holds up to higher costs:** with trading costs doubled, the Sharpe ratio is still 1.49.

## How far to trust it

- **It is not clearly better than a simple blend.** The gain over the original portfolio is significant (p = 0.02), but the 0.04 Sharpe gain over the static blend is not (p = 0.47).
- **It harvests known factors.** After adjusting for market, size, value, momentum, reversal and low volatility, the remaining alpha is 0.4% a year (t = 0.3).
- **One test year.** Eight models were frozen before it was opened. Adjusted for those eight trials, the deflated Sharpe ratio is 0.78, below the usual 0.95 bar.
- **The test was run again after a correction.** An audit found that book values were used before companies had published them. A four-month delay was added without refitting any model, which lowered the test Sharpe ratio from 1.72 to 1.64. All numbers here are the corrected ones.
- **Costs are modeled.** Borrow fees, financing and price impact are not included.

## How it works

1. **Learn:** Nelder-Mead searches five numbers, four signal weights and one overall scale, using January 2022 to June 2024 only. Each trial runs a fast copy of the daily optimizer.
2. **Select:** models are compared on July 2024 to June 2025, then frozen and hashed.
3. **Test:** the code refuses to run any date in the test year unless `UNLOCK_TEST=1` is set.
4. **Report:** every reported number comes from the exact daily optimizer (cvxopt), with limits on beta, industry, country, position size and turnover.

## Contents

| Path | What it is |
|---|---|
| `Report.pdf`, `Slides.pdf` | the write-up and the presentation |
| `report_source/`, `slides_source/` | their LaTeX sources; compile `main.tex` with pdfLaTeX |
| `code/README.md` | how to run everything |
| `code/src/` | data loading, risk model, optimizer, backtest, models and analysis |
| `code/results/` | saved runs, tables and figures |
| `code/audit/` | look-ahead and integrity checks with their saved outputs |
| `code/experiments/registry.csv` | every experiment, including the failed ones |
| `code/FROZEN_SPECS.md` | the eight frozen models |

The report and the code use different names:

| Report and slides | Code |
|---|---|
| Net P&L | M3 (`M3-five`) |
| Static Blend | TA (15/5/50/30) |
| Ridge | M1 (`M1-four`) |
| HW3 Baseline | M0 (`M0r`) |

## Data

The market data came from the course and **cannot be shared**. Files built from it, such as the signal inputs and the frozen signal panels, are left out too. Without them the training, backtests and table scripts cannot run, but you can read the saved results in `code/results/` and print the summary of every run:

```bash
cd code
python report.py
```

## License

Code is released under the [MIT License](LICENSE).

This is a research project, not investment advice.
