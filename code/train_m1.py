"""M1: conventional predictive model. Pooled ridge of forward cross-sectional returns on the feature set.
Hyper-parameters (horizon h, ridge) are chosen by mean validation rank-free Pearson IC against the
same-horizon label (pure predictive criterion). Labels respect the execution lag (first earnable return
is row t+2 for a feature row t) and label maturity (purged at the training boundary)."""
import sys, json, warnings, numpy as np
warnings.filterwarnings("ignore")
from src.cache import get_cache
from src.data import split_rows
from src.models import make_labels, fit_ridge, score_from_weights
from src.registry import log

feat_set = sys.argv[1] if len(sys.argv) > 1 else "all"
C = get_cache(); P = C["P"]; F = C["F"]; names = C["fnames"]
RAW = [k for k in names if k not in ("rev", "rec", "val", "mom")]
cols = [names.index(k) for k in {"all": names, "raw": RAW, "four": ["rev", "rec", "val", "mom"]}[feat_set]]
F = F[..., cols]; fn = [names[c] for c in cols]
a, b = split_rows(P.dates, "train"); va, vb = split_rows(P.dates, "valid")
rows = []
for h in (1, 5, 21):
    Y = make_labels(P, h)
    for ridge in (1e-4, 1e-2, 1e-1, 1.0):
        w = fit_ridge(F, Y, P, a, b, h, 2, ridge)
        S = score_from_weights(F, w, P.active)
        ics = []
        for t in range(va, vb - 2 - h):   # validation labels must also mature inside validation
            m = P.active[t] & np.isfinite(Y[t])
            if m.sum() > 30: ics.append(np.corrcoef(S[t, m], Y[t, m])[0, 1])
        ics = np.array(ics)
        # Newey-West-ish t-stat accounting for overlap of h-day labels: effective n = len/h
        tstat = ics.mean() / ics.std() * np.sqrt(len(ics) / h)
        rows.append(dict(h=h, ridge=ridge, valid_ic=ics.mean(), valid_t=tstat, w=dict(zip(fn, np.round(w, 4)))))
        print(f"h={h:2d} ridge={ridge:<6} valid IC {ics.mean():+.4f} t {tstat:+.2f}  w={np.round(w,3)}")
        log(id=f"M1_{feat_set}_h{h}_r{ridge}", model="M1", stage="select", description=f"ridge, features={feat_set}",
            objective="MSE forward return", selection="valid IC", params={"h": h, "ridge": ridge, "w": w.tolist()},
            metrics={"valid_ic": ics.mean(), "valid_t": tstat})
best = max(rows, key=lambda r: r["valid_ic"])
print("SELECTED", best)
Y = make_labels(P, best["h"])
w = fit_ridge(F, Y, P, a, b, best["h"], 2, best["ridge"])
S = score_from_weights(F, w, P.active)
np.save(f"results/alphas/M1_{feat_set}.npy", S.astype(np.float32))
json.dump(dict(best, features=fn, w=w.tolist()), open(f"results/M1_{feat_set}.json", "w"), indent=1, default=float)
