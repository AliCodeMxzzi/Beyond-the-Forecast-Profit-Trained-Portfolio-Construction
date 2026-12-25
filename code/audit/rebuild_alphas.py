"""Rebuild every frozen model's alpha panel from its frozen parameters.
mode 'check' : rebuild from the official data and compare with results/frozen/*.npy (reproducibility).
mode 'lag L' : same frozen parameters, but book-to-market (mtbv) is made available only L rows after its
               stamp (publication-lag correction). Writes results/alphas_lagL/*.npy. Frozen files untouched."""
import sys, os, json, pickle, copy, numpy as np, warnings; warnings.filterwarnings("ignore")
from src.data import load_panel, load_m0, split_rows
from src.features import cs_norm, build_features, build_raw2
from src.risk import rolling_beta
from src.crowding import state_vars

def build_all(P, m0):
    """Return {model: alpha (T,n) float32} using frozen parameters only."""
    F, fn = build_features(P, m0)
    F4 = F[..., [fn.index(k) for k in ("rev", "rec", "val", "mom")]]
    R2, r2n = build_raw2(P)
    beta, mkt = rolling_beta(P)
    a, b = split_rows(P.dates, "train")
    J = lambda f: json.load(open(f"results/{f}.json"))
    out = {}
    blend = lambda w: cs_norm(np.einsum("tnk,k->tn", F4, np.array(w, float)), P.active)
    out["M0r"] = blend([.5, .25, .15, .1])
    out["TA"] = blend([.15, .05, .5, .3])
    out["M1-four"] = cs_norm(np.einsum("tnk,k->tn", F4, np.array(J("M1_four")["w"])), P.active)
    out["M1-all"] = cs_norm(np.einsum("tnk,k->tn", F, np.array(J("M1_all")["w"])), P.active)
    j = J("D12_four_scale_util_m0"); out["M3-five"] = blend(j["w"]) * np.exp(j["log_scale"])
    j = J("M4_crowd_m0")
    ST = state_vars(dict(P=P, F=F, fnames=fn, mkt=mkt)); ST = (ST - ST[a:b].mean(0)) / ST[a:b].std(0)
    out["M4-crowd"] = blend(j["w"]) * np.exp(j["log_scale"] + ST @ np.array(j["c_state"]))[:, None]
    for nm, f in (("M4-raw", "M4raw_adam_eq"), ("M4-raw-cap", "M4rawcap_adam_eq")):
        j = J(f); keep = [r2n.index(k) for k in j["feats"]]
        out[nm] = cs_norm(np.einsum("tnk,k->tn", R2[..., keep], np.array(j["w"])), P.active) * np.exp(j["log_scale"])
    return {k: v.astype(np.float32) for k, v in out.items()}

FROZEN = {"M0r": None, "TA": "TA_static", "M1-four": "M1_four", "M1-all": "M1_all", "M3-five": "D12_four_scale_util_m0",
          "M4-crowd": "M4_crowd_m0", "M4-raw": "M4raw_adam_eq", "M4-raw-cap": "M4rawcap_adam_eq"}

if __name__ == "__main__":
    P = load_panel(); m0 = load_m0()
    if sys.argv[1] == "check":
        A = build_all(P, m0); t0 = 344
        for k, f in FROZEN.items():
            ref = m0["alphablend"] if f is None else np.load(f"results/frozen/{f}.npy")
            ref = np.nan_to_num(ref[t0:]).astype(float); new = A[k][t0:].astype(float)
            print(f"{k:11s} max|diff| {np.abs(ref-new).max():.2e}  corr {np.corrcoef(ref.ravel(), new.ravel())[0,1]:.6f}")
    else:
        L = int(sys.argv[2]); os.makedirs(f"results/alphas_lag{L}", exist_ok=True)
        P2 = copy.copy(P); M = np.full_like(P.mtbv, np.nan); M[L:] = P.mtbv[:-L]; P2.mtbv = M
        m2 = dict(m0); m2["alphaval"] = cs_norm(M, P.active)
        A = build_all(P2, m2)
        for k, v in A.items(): np.save(f"results/alphas_lag{L}/{k}.npy", v)
        print("written", list(A))
