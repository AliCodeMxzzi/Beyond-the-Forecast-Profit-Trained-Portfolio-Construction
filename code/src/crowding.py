"""Market-state and crowding variables (row t uses data through close t only).
comove_t: average pairwise correlation of industry-demeaned daily returns over rows t-62..t among the names in the
extreme deciles (long and short separately) of momentum and of value — a 'comomentum'-style crowding proxy
(Lou & Polk). mvol_t: 21-day realised vol of the cap-weighted market."""
import numpy as np
from .features import demean_groups

def state_vars(C, win=63):
    P = C["P"]; R = P.ret; act = P.active; F = C["F"]; names = C["fnames"]
    Rd = demean_groups(R, P.industry, act)
    T = R.shape[0]
    comove = np.full(T, np.nan)
    for t in range(win, T):
        m = np.where(act[t])[0]
        if len(m) < 50: continue
        vals = []
        for k in (names.index("mom"), names.index("val")):
            s = F[t, m, k]
            q = max(int(len(m) * 0.1), 10)
            order = np.argsort(s)
            for leg in (m[order[-q:]], m[order[:q]]):
                X = Rd[t - win + 1:t + 1][:, leg]
                X = X - X.mean(0); sd = X.std(0); ok = sd > 0
                Z = X[:, ok] / sd[ok]
                Cm = Z.T @ Z / win; n = Cm.shape[0]
                vals.append((Cm.sum() - n) / (n * (n - 1)))
        comove[t] = np.mean(vals)
    mk = C["mkt"]
    mvol = np.sqrt(np.convolve(mk ** 2, np.ones(21) / 21, "full")[:T])
    comove = np.nan_to_num(comove, nan=np.nanmean(comove))
    return np.stack([comove, mvol], 1)
