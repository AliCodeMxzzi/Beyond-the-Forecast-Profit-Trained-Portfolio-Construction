"""Write FROZEN_SPECS.md + results/frozen/manifest.json: every model that will see the locked test period,
with parameters, data windows, selection basis, dev-period exact results and SHA-256 of the alpha panel."""
import hashlib, json, os, shutil, numpy as np
os.makedirs("results/frozen", exist_ok=True)
def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
def res(rid):
    M = json.load(open(f"results/runs/{rid}.json"))
    return {s: {k: round(M[s][k], 3) for k in ("sharpe", "sharpe_gross", "pnl_total_M", "book_M", "trade_M", "cost_total_M", "deepest_dd_M")} for s in ("train", "valid")}
SPECS = [
 dict(name="M0r", role="Baseline: submitted HW3 alphablend (50/25/15/10) through the reimplemented exact QP",
      alpha="m0", run="E001_M0r", params="fixed weights rev .50 rec .25 val .15 mom .10 (HW3)", fit="none"),
 dict(name="TA", role="Reference: the TA's static blend 15/5/50/30", alpha="results/alphas/TA_static.npy", run="E009_TA_static",
      params="fixed weights rev .15 rec .05 val .50 mom .30", fit="none"),
 dict(name="M1-four", role="Predictive ML on the 4 HW3 alphas (conventional pipeline)", alpha="results/alphas/M1_four.npy", run="E014_M1_four",
      params="pooled ridge, label = 21-day fwd return from row t+2, ridge 1.0; h & ridge chosen by valid IC", fit="train 2022-01-03..2024-06-28 (labels purged at boundary)", json="results/M1_four.json"),
 dict(name="M1-all", role="Predictive ML on all 11 features", alpha="results/alphas/M1_all.npy", run="E002_M1_all",
      params="pooled ridge h=21 ridge 0.1, chosen by valid IC", fit="train", json="results/M1_all.json"),
 dict(name="M3-five (CANDIDATE)", role="Profit-trained 5-parameter policy: 4 HW3 alpha weights + aggressiveness scale, initialised at our submitted HW3 weights",
      alpha="results/alphas/D12_four_scale_util_m0.npy", run="E016_D12_util_m0",
      params="alpha = exp(ls)*cs_norm(w.[rev,rec,val,mom]); objective = ann. net P&L - 0.5*ann. var (EUR M) through unrolled differentiable QP (K=40), Nelder-Mead 150 evals, init = HW3 50/25/15/10",
      fit="train 2022-01-03..2024-06-28", json="results/D12_four_scale_util_m0.json"),
 dict(name="M4 (crowding)", role="Extension: 5-param policy + crowding (comomentum of extreme mom/val deciles) and market-vol conditioning of aggressiveness",
      alpha="results/alphas/M4_crowd_m0.npy", run="E019_M4_crowd",
      params="alpha = exp(ls + c1*z(crowd_t) + c2*z(mvol_t))*cs_norm(w.[rev,rec,val,mom]); utility; NM 250; HW3 init; z-scores use train moments",
      fit="train 2022-01-03..2024-06-28", json="results/M4_crowd_m0.json"),
 dict(name="M4-raw (original)", role="Non-academic arm: raw observations only (return blocks 1d..12m, log book/price, 45d rec-change sum, volume surprise, log cost; size & vol excluded)",
      alpha="results/alphas/M4raw_adam_eq.npy", run="E018_M4raw_adam",
      params="alpha = exp(ls)*cs_norm(w.raw10); utility; Adam full train window 30 steps; equal init",
      fit="train 2022-01-03..2024-06-28", json="results/M4raw_adam_eq.json"),
 dict(name="M4-raw-cap", role="As M4-raw with a two-sided training penalty targeting a EUR 77M average book (user-requested capacity test)",
      alpha="results/alphas/M4rawcap_adam_eq.npy", run="E021_M4rawcap",
      params="as M4-raw + 5*(book/77M - 1)^2 penalty in training", fit="train 2022-01-03..2024-06-28", json="results/M4rawcap_adam_eq.json"),
]
man = []
lines = ["# Frozen specifications for the locked test (2025-07-01 .. 2026-07-31)", "",
         "Common to all: exact cvxopt QP of PS3 (λ=1000, μ from calibration file, θ=min(1% ADV21, €150K), π=€1.25M, turnover €15M, "
         "industry ±€300K, country ±€100K, beta-neutral), costs tcost[t-1] ffilled, returns clipped ±50%, missing=0, "
         "signal at close t-1 → trade at t. Continuous run from 2022-01-03 (inventory carried into test). No refit: train-only parameters.", ""]
for s in SPECS:
    e = dict(s)
    if s["alpha"] != "m0":
        dst = f"results/frozen/{os.path.basename(s['alpha'])}"; shutil.copy(s["alpha"], dst); e["alpha_frozen"] = dst; e["sha256"] = sha(dst)
    else:
        e["sha256"] = sha("materials/hw3_b/hw3_submission.pkl"); e["alpha_frozen"] = "materials/hw3_b/hw3_submission.pkl[alphablend]"
    if "json" in s:
        j = json.load(open(s["json"])); e["weights"] = dict(zip(j.get("features", j.get("feats", [])), np.round(j["w"], 4).tolist()))
        if "log_scale" in j: e["log_scale"] = round(j["log_scale"], 4)
        if any(abs(v) > 0 for v in j.get("c_state", [0, 0])): e["c_state"] = [round(v, 4) for v in j["c_state"]]
    e["dev_results"] = res(s["run"])
    man.append(e)
    lines += [f"## {s['name']}", f"- Role: {s['role']}", f"- Parameters: {s['params']}"]
    if "weights" in e: lines.append(f"- Learned weights: {e['weights']}" + (f"; log-scale {e['log_scale']} (×{np.exp(e['log_scale']):.3f})" if "log_scale" in e else ""))
    if "c_state" in e: lines.append(f"- State coefficients (crowding, market vol): {e['c_state']}")
    lines += [f"- Fitted on: {s['fit']}", f"- Alpha file: `{e['alpha_frozen']}` sha256 `{e['sha256'][:16]}…`",
              f"- Dev results (exact QP): train {e['dev_results']['train']}", f"  valid {e['dev_results']['valid']}", ""]
json.dump(man, open("results/frozen/manifest.json", "w"), indent=1, default=float)
open("FROZEN_SPECS.md", "w", encoding="utf-8").write("\n".join(lines))
print("\n".join(lines))
