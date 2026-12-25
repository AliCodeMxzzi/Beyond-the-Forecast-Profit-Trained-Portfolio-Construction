"""Build and cache everything shared by all experiments (features, betas, covariances)."""
import os, pickle, numpy as np
from .data import load_panel, load_m0, ROOT
from .features import build_features
from .risk import monthly_covariances, rolling_beta

CACHE = os.path.join(ROOT, "results", "cache.pkl")

def get_cache(rebuild=False):
    if os.path.exists(CACHE) and not rebuild:
        with open(CACHE, "rb") as f:
            return pickle.load(f)
    P = load_panel(); m0 = load_m0()
    F, names = build_features(P, m0)
    beta, mkt = rolling_beta(P)
    t0 = m0["t0"]
    covs, shrink = monthly_covariances(P, t0, len(P.dates))   # covariance uses only past rows
    C = dict(P=P, F=F.astype(np.float32), fnames=names, beta=beta, mkt=mkt, covs=covs, shrink=shrink, t0=t0,
             m0_alpha=m0["alphablend"])
    with open(CACHE, "wb") as f:
        pickle.dump(C, f, protocol=4)
    return C
