"""Exact daily cvxopt QP from Problem Set 3 (identical for every model; only alpha changes).

  max_x  a'x - lam * tau'|x-w| - mu * x'Sigma x
  s.t.   beta'x = 0, |x_i| <= pi (dynamic band for inherited breaches), |x_i-w_i| <= theta_i,
         1'|x-w| <= 0.15, |net industry| <= 0.003, |net country| <= 0.001,
         names no longer active can only be reduced.
Variables y,z >= 0 (buys, sells), x = w + y - z, all in units of EUR 100M.
"""
from __future__ import annotations
import numpy as np
import cvxopt
from cvxopt import matrix, spmatrix, sparse

cvxopt.solvers.options.update(dict(show_progress=False, abstol=1e-9, reltol=1e-8, feastol=1e-9, maxiters=200))

PI = 0.0125
TURN = 0.15
IND_LIM = 0.003
CTY_LIM = 0.001


def x_bounds(w, theta, active):
    lo = np.where(active, np.maximum(-PI, w - theta), np.where(w > 0, np.maximum(0, w - theta), w))
    hi = np.where(active, np.minimum(PI, w + theta), np.where(w > 0, w, np.minimum(0, w + theta)))
    bad = lo > hi  # inherited breach not fixable in one day: take the maximal corrective trade
    corr = np.where(w > 0, w - theta, w + theta)
    lo = np.where(bad, corr, lo); hi = np.where(bad, corr, hi)
    return lo, hi, int(bad.sum())


def solve_day(alpha, w, tau, theta, active, beta, Sigma, mu, lam, ind, cty, turn=TURN):
    n = len(w)
    lo, hi, nbad = x_bounds(w, theta, active)
    D = np.block([[Sigma, -Sigma], [-Sigma, Sigma]])
    P = matrix(2 * mu * D)
    g = 2 * mu * Sigma @ w
    q = matrix(np.r_[-alpha + lam * tau + g, alpha + lam * tau - g])
    I = spmatrix(1.0, range(n), range(n))
    Z = spmatrix([], [], [], (n, n))
    rows = [sparse([[-I, Z], [Z, -I]]),            # y,z >= 0
            sparse([[I, Z], [Z, I]]),              # y,z <= theta
            sparse([[I], [-I]]),                   # x <= hi
            sparse([[-I], [I]]),                   # -x <= -lo
            matrix(1.0, (1, 2 * n))]               # turnover
    h = [np.zeros(2 * n), np.r_[theta, theta], hi - w, -(lo - w), np.array([turn])]
    groups = []
    for codes, lim in ((ind, IND_LIM), (cty, CTY_LIM)):
        for gval in np.unique(codes):
            m = (codes == gval).astype(float)
            groups.append((m, lim))
    def group_rows(dynamic):
        Gs, hs = [], []
        for m, lim in groups:
            gw = m @ w
            L = max(lim, abs(gw)) if dynamic else lim
            Gs.append(np.r_[m, -m]); hs.append(L - gw)
            Gs.append(np.r_[-m, m]); hs.append(L + gw)
        return np.array(Gs), np.array(hs)
    A = matrix(np.r_[beta, -beta].reshape(1, -1))
    b = matrix(np.array([-beta @ w]))
    status = "hard"
    for mode in ("hard", "dynamic", "nogroups"):
        if mode == "nogroups":
            G = sparse(rows); H = np.concatenate(h)
        else:
            Gg, hg = group_rows(mode == "dynamic")
            G = sparse(rows + [matrix(Gg)]); H = np.concatenate(h + [hg])
        try:
            sol = cvxopt.solvers.qp(P, q, G, matrix(H), A, b)
        except (ValueError, ArithmeticError):
            continue
        if sol["status"] == "optimal":
            status = mode
            v = np.array(sol["x"]).ravel()
            x = w + v[:n] - v[n:]
            return x, status, nbad
    return w.copy(), "failed", nbad
