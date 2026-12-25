# Frozen specifications for the locked test (2025-07-01 .. 2026-07-31)

Common to all: exact cvxopt QP of PS3 (λ=1000, μ from calibration file, θ=min(1% ADV21, €150K), π=€1.25M, turnover €15M, industry ±€300K, country ±€100K, beta-neutral), costs tcost[t-1] ffilled, returns clipped ±50%, missing=0, signal at close t-1 → trade at t. Continuous run from 2022-01-03 (inventory carried into test). No refit: train-only parameters.

## M0r
- Role: Baseline: submitted HW3 alphablend (50/25/15/10) through the reimplemented exact QP
- Parameters: fixed weights rev .50 rec .25 val .15 mom .10 (HW3)
- Fitted on: none
- Alpha file: `materials/hw3_b/hw3_submission.pkl[alphablend]` sha256 `a9681eca6e596c87…`
- Dev results (exact QP): train {'sharpe': 0.099, 'sharpe_gross': 0.702, 'pnl_total_M': 0.441, 'book_M': 88.586, 'trade_M': 6.559, 'cost_total_M': 2.679, 'deepest_dd_M': 3.486}
  valid {'sharpe': -0.418, 'sharpe_gross': 0.139, 'pnl_total_M': -0.707, 'book_M': 85.009, 'trade_M': 5.399, 'cost_total_M': 0.943, 'deepest_dd_M': 1.907}

## TA
- Role: Reference: the TA's static blend 15/5/50/30
- Parameters: fixed weights rev .15 rec .05 val .50 mom .30
- Fitted on: none
- Alpha file: `results/frozen/TA_static.npy` sha256 `a49e549b9f50d8ba…`
- Dev results (exact QP): train {'sharpe': 1.034, 'sharpe_gross': 1.176, 'pnl_total_M': 3.507, 'book_M': 72.794, 'trade_M': 1.204, 'cost_total_M': 0.482, 'deepest_dd_M': 1.752}
  valid {'sharpe': 1.972, 'sharpe_gross': 2.069, 'pnl_total_M': 3.185, 'book_M': 76.992, 'trade_M': 0.908, 'cost_total_M': 0.156, 'deepest_dd_M': 0.767}

## M1-four
- Role: Predictive ML on the 4 HW3 alphas (conventional pipeline)
- Parameters: pooled ridge, label = 21-day fwd return from row t+2, ridge 1.0; h & ridge chosen by valid IC
- Learned weights: {'rev': -0.0091, 'rec': -0.0047, 'val': 0.0159, 'mom': 0.0144}
- Fitted on: train 2022-01-03..2024-06-28 (labels purged at boundary)
- Alpha file: `results/frozen/M1_four.npy` sha256 `a0256b968e84cd47…`
- Dev results (exact QP): train {'sharpe': 0.807, 'sharpe_gross': 0.992, 'pnl_total_M': 2.957, 'book_M': 73.759, 'trade_M': 1.686, 'cost_total_M': 0.675, 'deepest_dd_M': 2.571}
  valid {'sharpe': 2.034, 'sharpe_gross': 2.176, 'pnl_total_M': 3.327, 'book_M': 77.351, 'trade_M': 1.391, 'cost_total_M': 0.233, 'deepest_dd_M': 0.798}

## M1-all
- Role: Predictive ML on all 11 features
- Parameters: pooled ridge h=21 ridge 0.1, chosen by valid IC
- Learned weights: {'rev': -0.0225, 'rec': -0.0094, 'val': 0.0277, 'mom': 0.0267, 'rev1_ind': -0.0004, 'rev5_ind': 0.0103, 'ind_mom5': 0.0063, 'vol_surprise': -0.0005, 'rev5_x_lowvol': 0.0041, 'lowvol': -0.0041, 'cheap_to_trade': 0.0001}
- Fitted on: train
- Alpha file: `results/frozen/M1_all.npy` sha256 `486c98ad2edc0358…`
- Dev results (exact QP): train {'sharpe': 0.793, 'sharpe_gross': 1.005, 'pnl_total_M': 2.938, 'book_M': 75.656, 'trade_M': 1.956, 'cost_total_M': 0.784, 'deepest_dd_M': 2.582}
  valid {'sharpe': 1.954, 'sharpe_gross': 2.119, 'pnl_total_M': 3.19, 'book_M': 77.411, 'trade_M': 1.611, 'cost_total_M': 0.27, 'deepest_dd_M': 0.891}

## M3-five (CANDIDATE)
- Role: Profit-trained 5-parameter policy: 4 HW3 alpha weights + aggressiveness scale, initialised at our submitted HW3 weights
- Parameters: alpha = exp(ls)*cs_norm(w.[rev,rec,val,mom]); objective = ann. net P&L - 0.5*ann. var (EUR M) through unrolled differentiable QP (K=40), Nelder-Mead 150 evals, init = HW3 50/25/15/10
- Learned weights: {'rev': 0.329, 'rec': -0.11, 'val': 0.65, 'mom': 0.676}; log-scale 0.1334 (×1.143)
- Fitted on: train 2022-01-03..2024-06-28
- Alpha file: `results/frozen/D12_four_scale_util_m0.npy` sha256 `ac0053d78f50e074…`
- Dev results (exact QP): train {'sharpe': 1.174, 'sharpe_gross': 1.412, 'pnl_total_M': 4.514, 'book_M': 82.853, 'trade_M': 2.272, 'cost_total_M': 0.916, 'deepest_dd_M': 1.493}
  valid {'sharpe': 2.409, 'sharpe_gross': 2.59, 'pnl_total_M': 4.314, 'book_M': 85.252, 'trade_M': 1.868, 'cost_total_M': 0.321, 'deepest_dd_M': 0.837}

## M4 (crowding)
- Role: Extension: 5-param policy + crowding (comomentum of extreme mom/val deciles) and market-vol conditioning of aggressiveness
- Parameters: alpha = exp(ls + c1*z(crowd_t) + c2*z(mvol_t))*cs_norm(w.[rev,rec,val,mom]); utility; NM 250; HW3 init; z-scores use train moments
- Learned weights: {'rev': 0.374, 'rec': -0.034, 'val': 0.826, 'mom': 0.42}; log-scale -0.5153 (×0.597)
- State coefficients (crowding, market vol): [0.4282, 0.4946]
- Fitted on: train 2022-01-03..2024-06-28
- Alpha file: `results/frozen/M4_crowd_m0.npy` sha256 `efa824a04185283a…`
- Dev results (exact QP): train {'sharpe': 1.572, 'sharpe_gross': 1.788, 'pnl_total_M': 6.663, 'book_M': 78.097, 'trade_M': 2.248, 'cost_total_M': 0.944, 'deepest_dd_M': 1.096}
  valid {'sharpe': 2.416, 'sharpe_gross': 2.537, 'pnl_total_M': 2.65, 'book_M': 52.987, 'trade_M': 0.76, 'cost_total_M': 0.135, 'deepest_dd_M': 0.442}

## M4-raw (original)
- Role: Non-academic arm: raw observations only (return blocks 1d..12m, log book/price, 45d rec-change sum, volume surprise, log cost; size & vol excluded)
- Parameters: alpha = exp(ls)*cs_norm(w.raw10); utility; Adam full train window 30 steps; equal init
- Learned weights: {'ret_1_1': 0.0525, 'ret_2_5': 0.0115, 'ret_6_21': -0.1495, 'ret_22_63': -0.0003, 'ret_64_126': 0.4126, 'ret_127_252': 0.7368, 'log_mtbv': 0.386, 'rec_sum45': -0.1448, 'vol_surprise': -0.0268, 'log_tcost': -0.3017}; log-scale -0.2098 (×0.811)
- Fitted on: train 2022-01-03..2024-06-28
- Alpha file: `results/frozen/M4raw_adam_eq.npy` sha256 `3811018ed11e99c0…`
- Dev results (exact QP): train {'sharpe': 1.202, 'sharpe_gross': 1.322, 'pnl_total_M': 2.399, 'book_M': 38.608, 'trade_M': 0.601, 'cost_total_M': 0.238, 'deepest_dd_M': 0.911}
  valid {'sharpe': 0.883, 'sharpe_gross': 0.964, 'pnl_total_M': 0.887, 'book_M': 42.85, 'trade_M': 0.484, 'cost_total_M': 0.081, 'deepest_dd_M': 0.514}

## M4-raw-cap
- Role: As M4-raw with a two-sided training penalty targeting a EUR 77M average book (user-requested capacity test)
- Parameters: as M4-raw + 5*(book/77M - 1)^2 penalty in training
- Learned weights: {'ret_1_1': -0.0059, 'ret_2_5': -0.0749, 'ret_6_21': -0.0039, 'ret_22_63': -0.2953, 'ret_64_126': 0.2233, 'ret_127_252': 0.7765, 'log_mtbv': 0.4387, 'rec_sum45': 0.2289, 'vol_surprise': -0.0815, 'log_tcost': -0.0531}; log-scale 0.1868 (×1.205)
- Fitted on: train 2022-01-03..2024-06-28
- Alpha file: `results/frozen/M4rawcap_adam_eq.npy` sha256 `54c06fd506d8a554…`
- Dev results (exact QP): train {'sharpe': 0.961, 'sharpe_gross': 1.218, 'pnl_total_M': 3.311, 'book_M': 77.397, 'trade_M': 2.198, 'cost_total_M': 0.884, 'deepest_dd_M': 2.312}
  valid {'sharpe': 0.766, 'sharpe_gross': 0.954, 'pnl_total_M': 1.26, 'book_M': 79.072, 'trade_M': 1.791, 'cost_total_M': 0.309, 'deepest_dd_M': 0.96}
