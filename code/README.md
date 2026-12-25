# Beyond the Forecast: code

How to run the project. For the overview and results, see the [main README](../README.md).

**What the code does.** It changes one thing in the Problem Set 3 backtest. The weights that combine the four
alphas (and one overall alpha scale) are learned by maximizing the book's net P&L minus half its variance. The five
parameters are searched with Nelder–Mead (derivative-free, 150 evaluations, started at the Problem Set 3 weights,
training period only); each evaluation runs a 40-iteration replica of the Problem Set 3 optimizer. Data, alphas, risk
model, λ, μ, costs, limits and timing are unchanged. Every reported number comes from the exact cvxopt backtest in
`src/backtest.py`. Methodology details and conventions are in `METHODOLOGY.md`.

**Names used in the report and slides.**

| Report and slides | Code and registry | What it is |
|---|---|---|
| Net P&L | M3, `M3-five`, `D12_four_scale_util_m0` | the frozen profit-trained policy |
| Static Blend | TA, `TA` | fixed 15/5/50/30 blend |
| Ridge | M1, `M1-four` | ridge return forecast on the four alphas |
| HW3 Baseline | M0, `M0r` | our submitted Problem Set 3 blend, 50/25/15/10 |

## 1. Data (not included)

The course data and the files built from it cannot be shared. The backtests, training, audits, tables and figures all need them:

| File, relative to this folder | What it is |
|---|---|
| `hw3_input.pickle` | course data panel: prices, returns, volume, book values, recommendations and costs |
| `calibration_parameters.csv` | the course's risk and cost parameters (λ, μ) |
| `data_meta/stock_meta.csv` | industry and listing venue of each stock |
| `materials/hw3_b/hw3_submission.pkl` | the original portfolio from Problem Set 3: its four signals and its blend |
| `results/frozen/*.npy` | signal panels of the frozen models; their sha256 hashes are in `results/frozen/manifest.json` |

## 2. Environment

Python 3.11, numpy 2.0, pandas 2.2, scipy 1.13, cvxopt 1.3.3, torch 2.x (CPU only), scikit-learn 1.5, matplotlib, tabulate.

```
pip install numpy==2.0.1 pandas==2.2.2 scipy==1.13.1 cvxopt==1.3.3 torch scikit-learn matplotlib tabulate
```

## 3. Reproduce the reported results (about 1.5 hours on a laptop; each full backtest takes about 15 minutes)

```bash
export PYTHONPATH=.                 # Windows PowerShell: $env:PYTHONPATH="."
python -c "from src.cache import get_cache; get_cache(True)"   # panel, features, betas, monthly covariances

# rebuild every frozen model's alpha from its frozen parameters and check it against results/frozen/
python audit/rebuild_alphas.py check
# reported setting: book-to-market enters 84 trading days (4 months) after its fiscal-year-end stamp
python audit/rebuild_alphas.py lag 84

# exact backtests, Jan 2022 - Jul 2026 (the test year requires an explicit unlock)
export UNLOCK_TEST=1
for m in M0r TA M1-four M1-all M3-five M4-crowd M4-raw M4-raw-cap; do
  python run_exact.py C84_$m results/alphas_lag84/$m.npy --period full
done
# decomposition of the improvement (Table 2 of the report)
python run_exact.py X84_M3mix_scale1  results/alphas_lag84/M3-five.npy --scale 0.87512 --period full
python run_exact.py X84_M0mix_scaleM3 results/alphas_lag84/M0r.npy     --scale 1.14271 --period full
python -c "import numpy as np; np.save('results/alphas_lag84/taumult3.npy', np.full((1520,391),3.0,np.float32))"
python run_exact.py X84_M0_tau3 results/alphas_lag84/M0r.npy --band results/alphas_lag84/taumult3.npy --period full

# attribution (factors built from the panel, HML with the same lag), tables, figures
for m in M0r TA M1-four M1-all M3-five M4-crowd M4-raw M4-raw-cap; do
  FACTORS=results/factors_lag84.pkl MTBV_LAG=84 python attribution.py C84_$m test full
done
python make_tables.py      # -> results/tables/oos_tables.md and one CSV per table
python make_figures.py     # -> results/fig1_cum_pnl.png, results/fig2_gross_cost_net.png
```

`results/runs/` already contains the reported backtests (`C84_*`, `X84_*`), so `make_tables.py` and `make_figures.py` do not
need them re-run. Both scripts still read the course data for its dates. `python report.py` needs no data.

## 4. Re-train the models (optional)

```bash
python train_m1.py four        # M1: pooled ridge on the 4 alphas, horizon and penalty chosen on validation IC
python train_m1.py all         # M1 on all 11 features
python train_policy.py D12_four_scale_util_m0 --feats four --init m0 --opt nm --objective utility --learn_scale --steps 150 --K 40   # M3
python train_policy.py M4_crowd_m0 --feats four --init m0 --opt nm --objective utility --learn_scale --state --steps 250 --K 40     # M4 crowding
python -c "import pickle; from src.cache import get_cache; from src.features import build_raw2; pickle.dump(build_raw2(get_cache()['P']), open('results/raw2.pkl','wb'))"
python -c "import pickle; from src.cache import get_cache; from src.crowding import state_vars; pickle.dump(state_vars(get_cache()), open('results/state.pkl','wb'))"
python train_policy.py M4raw_adam_eq --feats raw2_nosize --init eq --opt adam --objective utility --learn_scale --steps 30 --K 40          # M4 raw
python train_policy.py M4rawcap_adam_eq --feats raw2_nosize --init eq --opt adam --objective utility --learn_scale --book_target 77 --steps 30 --K 40   # M4 raw, capital target
python freeze_specs.py         # writes FROZEN_SPECS.md and results/frozen/ (copies + sha256)
```

Training uses the train split only (2022-01-03 to 2024-06-28). Model choice used validation (2024-07-01 to 2025-06-30).
`src/backtest.py` refuses to run any date in the test year (2025-07-01 to 2026-07-31) unless `UNLOCK_TEST=1` is set.

## 5. Audit (look-ahead and integrity)

```bash
python audit/prefix_invariance.py 2023-03-01 2024-07-01 2025-07-01 2026-02-02   # randomise all data after a cutoff; past trades must not change
python audit/m0_alpha_timing.py         # lead/lag timing of the four Problem Set 3 alphas
python audit/data_timing.py             # timestamps of book value, recommendations, universe, costs
python audit/backtest_integrity_c84.py  # P&L = gross - cost, cost recomputation, hard constraints, Sharpe/book recomputation
python audit/backtest_integrity.py      # same checks on the original locked runs, plus the frozen-file hashes and the test-access log
```

The outputs of the audits are saved as `audit/*.out`. Two of them list vendor prices and are not included.

## Layout

- `src/data.py`: loads the official files, point-in-time conventions, splits.
- `src/risk.py`: monthly Ledoit-Wolf covariance and rolling betas.
- `src/qp.py`: the daily cvxopt problem with all limits.
- `src/backtest.py`: exact backtest, metrics, test-year lock.
- `src/features.py`: point-in-time features.
- `src/models.py`: ridge (M1) and the differentiable unrolled optimizer used for training.
- `src/crowding.py`: crowding gauge.
- `src/analysis.py`: factor attribution, block bootstrap, deflated Sharpe.
- `src/registry.py`: appends every run to `experiments/registry.csv`.
- `run_exact.py`: exact backtest of a saved alpha panel.
- `train_m1.py`, `train_m2.py` (first profit-trained version), `train_policy.py` (final trainer).
- `freeze_specs.py`, `FROZEN_SPECS.md`, `results/frozen/`: frozen models and their hashes.
- `experiments/registry.csv`: every experiment, including failures and diagnostics.
- `audit/`: look-ahead and integrity tests with their saved outputs.

## Registry and run labels

`experiments/registry.csv` and `results/runs/` keep every run, original and corrected; nothing has been deleted.

| Prefix | What it is |
|---|---|
| `E0xx`, `M1_*`, `M2*`, `M3*`, `M4*`, `D*`, `smoke` | development: training, selection and diagnostic runs (train and validation only) |
| `T01`–`T08` | original locked-test runs of the eight frozen models, before the book-value publication lag was added to the evaluation |
| `C84_*` | **reported results**: the same frozen models, with book values entering 84 trading days (four months) after fiscal year-end |
| `C42_*` | the same check with a two-month lag (registry only) |
| `X84_*` | attribution counterfactuals (Table 2 of the report), four-month lag |
| `RETRACT_raw` | a note retracting an early conclusion |

Model parameters were frozen once (`FROZEN_SPECS.md`, hashes in `results/frozen/manifest.json`) and were not re-fitted
for the corrected evaluation: `audit/rebuild_alphas.py lag 84` rebuilds each frozen model's alpha from its frozen
parameters with lagged book values.
