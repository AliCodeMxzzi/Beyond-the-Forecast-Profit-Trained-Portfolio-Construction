"""M1 (predictive ridge) and M2/M3 (profit-trained) linear signal models.

All models share the same information set F (T,n,K) and the same output map:
    score_t = cs_normalize(F_t @ w)     (HW3 contract: demean, standardize, winsorize)
and the same exact QP execution. M1 picks w to predict returns; M2 picks w to maximise net Sharpe of a
differentiable approximation of the trading process; M3 additionally learns the trading aggressiveness
(alpha scale s, i.e. the width of the no-trade region lam*tau/s) and its dependence on cost/state.
"""
from __future__ import annotations
import numpy as np
import torch
from .features import cs_norm

# ----------------------------------------------------------------------------------------------- M1

def make_labels(P, h, lag=2):
    """Label aligned to feature row t: sum of returns rows t+lag .. t+lag+h-1 (first executable return
    for a decision made with close-t information is row t+2), cross-sectionally demeaned."""
    R = P.ret; T, n = R.shape
    c = np.vstack([np.zeros((1, n)), np.cumsum(R, 0)])
    Y = np.full((T, n), np.nan)
    for t in range(T - lag - h + 1):
        Y[t] = c[t + lag + h] - c[t + lag]
    for t in range(T):
        m = P.active[t] & np.isfinite(Y[t])
        if m.any():
            Y[t, m] -= Y[t, m].mean()
            Y[t, ~m] = np.nan
    return Y


def fit_ridge(F, Y, P, a, b, h, lag, ridge):
    """Pooled ridge on rows a..b with forward-label maturity: only labels fully realised before row b
    (i.e. feature rows t with t+lag+h-1 < b) are used. Labels are winsorised at 5 cross-sectional sd."""
    last = b - lag - h  # last feature row whose label matured inside the training window
    X, y = [], []
    for t in range(a, last + 1):
        m = P.active[t] & np.isfinite(Y[t])
        if m.sum() < 10:
            continue
        yy = Y[t, m]; s = yy.std()
        X.append(F[t, m]); y.append(np.clip(yy / s, -5, 5) if s > 0 else yy)
    X = np.concatenate(X); y = np.concatenate(y)
    K = X.shape[1]
    w = np.linalg.solve(X.T @ X + ridge * len(y) * np.eye(K), X.T @ y)
    return w


def score_from_weights(F, w, active):
    return cs_norm(np.einsum("tnk,k->tn", F, w), active)


def ic_series(S, R, active, a, b, lag=2):
    out = []
    for t in range(a, b - lag):
        m = active[t] & (S[t] != 0)
        if m.sum() > 30 and S[t, m].std() > 0:
            out.append(np.corrcoef(S[t, m], R[t + lag, m])[0, 1])
    return np.array(out)

# ----------------------------------------------------------------------------- surrogate simulator

class Surrogate:
    """Differentiable approximation of the daily QP: diagonal risk, closed-form soft-threshold
    (no-trade band), trade caps, position caps, turnover cap, beta projection, inactive names reduce
    only. Exact inventory evolution and the M0 cost/P&L accounting."""

    def __init__(self, C, a, b, mu_mult=1.0, dtype=torch.float64):
        P = C["P"]; self.a, self.b = a, b
        tt = lambda x: torch.tensor(np.asarray(x), dtype=dtype)
        rows = slice(a - 1, b)  # need feature row a-1 for first trade on row a
        self.F = tt(C["F"][rows]); self.act = tt(P.active[rows].astype(float))
        self.R = tt(P.ret[a:b]); self.tc = tt(P.tcost_exec[a:b]); self.theta = tt(P.theta[a:b] / 1e8)
        self.beta = tt(C["beta"][rows]); self.mu = tt(P.mu[a:b]) * mu_mult; self.lam = P.lam
        # daily diagonal variances from the monthly covariance in force
        var = np.zeros((b - a, P.ret.shape[1]))
        keys = sorted(C["covs"])
        for i, t in enumerate(range(a, b)):
            k = max(x for x in keys if x <= t); c = C["covs"][k]
            v = c["var_fallback"].copy(); v[c["names"]] = np.diag(c["Sigma"])
            var[i] = v
        self.var = tt(np.maximum(var, 1e-6))
        # neutrality projector per day: A = [beta; industry dummies; country dummies] over active names
        n = P.ret.shape[1]
        D = np.concatenate([np.eye(len(P.ind_names))[P.industry], np.eye(len(P.cty_names))[P.country]], 1).T
        self.A, self.Minv = [], []
        for i, t in enumerate(range(a, b)):
            act = P.active[t - 1]
            A = np.vstack([C["beta"][t - 1], D]) * act
            A = A[np.abs(A).sum(1) > 0]
            M = np.linalg.pinv(A @ A.T)
            self.A.append(tt(A)); self.Minv.append(tt(M))
        self.neutral = True
        self.post_beta = False

    @staticmethod
    def cs_norm_t(s, act):
        m = act
        cnt = m.sum(-1, keepdim=True).clamp(min=1)
        s = s * m
        for _ in range(2):
            mu = (s * m).sum(-1, keepdim=True) / cnt
            s = (s - mu) * m
            sd = torch.sqrt((s * s).sum(-1, keepdim=True) / cnt).clamp(min=1e-8)
            s = 3 * torch.tanh(s / sd / 3)  # smooth winsorisation
        return s * m

    def run(self, alpha_all, scale=None, band_mult=None, W0=None, warmup=0):
        """alpha_all: (b-a+1, n) normalised scores for feature rows a-1..b-1. scale: (b-a,) or scalar.
        band_mult: (b-a, n) multiplier on the no-trade band (M3). Returns daily pnl (b-a,)."""
        Tn, n = self.R.shape
        W = torch.zeros(n, dtype=self.R.dtype) if W0 is None else W0
        pnls, books, trades = [], [], []
        PI, TURN = 0.0125, 0.15
        for i in range(Tn):
            act = self.act[i]
            al = alpha_all[i] * act
            if scale is not None:
                al = al * (scale[i] if torch.is_tensor(scale) and scale.dim() > 0 else scale)
            den = 2 * self.mu[i] * self.var[i]
            u = al / den
            if self.neutral:  # neutralise the target (beta, industry, country) before the no-trade band
                A = self.A[i]; u = (u - A.T @ (self.Minv[i] @ (A @ (u * act)))) * act
            band = self.lam * self.tc[i] / den
            if band_mult is not None:
                band = band * band_mult[i]
            dv = u - W
            tr = torch.sign(dv) * torch.relu(dv.abs() - band)
            th = self.theta[i]
            tr = torch.clamp(tr, -th, th)
            x = torch.clamp(W + tr, -PI, PI)
            # names no longer active: reduce only, by up to theta
            red = -torch.sign(W) * torch.minimum(W.abs(), th)
            x = act * x + (1 - act) * (W + red)
            # beta neutrality by projection on active names
            if self.post_beta:
                bb = self.beta[i] * act
                x = x - bb * (bb @ x) / (bb @ bb).clamp(min=1e-8)
            tr = x - W
            tot = tr.abs().sum()
            tr = tr * torch.clamp(TURN / tot.clamp(min=1e-12), max=1.0)
            pnl = W @ self.R[i] - tr.abs() @ self.tc[i]
            W = W * (1 + self.R[i]) + tr
            pnls.append(pnl); books.append(W.abs().sum()); trades.append(tr.abs().sum())
        return torch.stack(pnls) * 1e8, torch.stack(books) * 1e8, torch.stack(trades) * 1e8


def sharpe_t(p):
    return p.mean() / p.std().clamp(min=1e-9) * np.sqrt(252)


class UnrolledQP(Surrogate):
    """Differentiable approximation of the exact daily QP by K unrolled FISTA iterations with the full
    monthly covariance:  x <- clamp_box( w + soft( v - eta*grad - w, eta*lam*tau ) ), then projection on
    the beta/industry/country-neutral subspace (alternating projections; approximate), warm-started at
    yesterday's solution. Turnover cap applied by scaling the trade."""

    def __init__(self, C, a, b, K=30, mu_mult=1.0, dtype=torch.float64):
        super().__init__(C, a, b, mu_mult=mu_mult, dtype=dtype)
        P = C["P"]; n = P.ret.shape[1]
        keys = sorted(C["covs"]); self.month_of = []
        mats, self.eta = [], []
        for k in keys:
            c = C["covs"][k]
            S = np.diag(c["var_fallback"]).astype(float)
            S[np.ix_(c["names"], c["names"])] = c["Sigma"]
            mats.append(S)
        self.Sig = torch.tensor(np.array(mats), dtype=dtype)
        self.lmax = torch.linalg.eigvalsh(self.Sig)[:, -1]
        for t in range(a, b):
            self.month_of.append(max(i for i, k in enumerate(keys) if k <= t))
        self.K = K
        self.penalty_mult = 1.0   # multiplier on cost in the optimizer objective
        self.charge_mult = 1.0    # multiplier on cost charged to P&L

    def solve(self, i, al, W, act, band_scale=None):
        Sig = self.Sig[self.month_of[i]]; mu = self.mu[i]
        eta = 1.0 / (2 * mu * self.lmax[self.month_of[i]])
        th = self.theta[i]
        lo = torch.maximum(torch.full_like(W, -0.0125), W - th)
        hi = torch.minimum(torch.full_like(W, 0.0125), W + th)
        bad = lo > hi
        corr = torch.where(W > 0, W - th, W + th)
        lo = torch.where(bad, corr, lo); hi = torch.where(bad, corr, hi)
        # inactive: reduce only
        lo = torch.where(act > 0, lo, torch.where(W > 0, torch.clamp(W - th, min=0), W))
        hi = torch.where(act > 0, hi, torch.where(W > 0, W, torch.clamp(W + th, max=0)))
        tau = self.lam * self.tc[i] * self.penalty_mult
        if band_scale is not None:
            tau = tau * band_scale
        A, M = self.A[i], self.Minv[i]
        x = W.clone(); y = x; tk = 1.0
        for _ in range(self.K):
            g = 2 * mu * (Sig @ y) - al
            v = y - eta * g - W
            xn = W + torch.sign(v) * torch.relu(v.abs() - eta * tau)
            xn = xn - A.T @ (M @ (A @ (xn * act))) * act   # neutrality (active names)
            xn = torch.minimum(torch.maximum(xn, lo), hi)
            tn = (1 + np.sqrt(1 + 4 * tk * tk)) / 2
            y = xn + (tk - 1) / tn * (xn - x)
            x, tk = xn, tn
        return x

    def run(self, alpha_all, scale=None, band_mult=None, W0=None, warmup=0):
        Tn, n = self.R.shape
        W = torch.zeros(n, dtype=self.R.dtype) if W0 is None else W0
        pnls, books, trades, gs, cs = [], [], [], [], []
        for i in range(Tn):
            act = self.act[i]
            al = alpha_all[i] * act
            if scale is not None:
                al = al * (scale[i] if torch.is_tensor(scale) and scale.dim() > 0 else scale)
            x = self.solve(i, al, W, act, None if band_mult is None else band_mult[i])
            tr = x - W
            tot = tr.abs().sum()
            tr = tr * torch.clamp(0.15 / tot.clamp(min=1e-12), max=1.0)
            g = W @ self.R[i]; c = tr.abs() @ self.tc[i] * self.charge_mult
            pnl = g - c
            W = W * (1 + self.R[i]) + tr
            pnls.append(pnl); books.append(W.abs().sum()); trades.append(tr.abs().sum()); gs.append(g); cs.append(c)
        self.last_gross = torch.stack(gs) * 1e8; self.last_cost = torch.stack(cs) * 1e8
        return torch.stack(pnls) * 1e8, torch.stack(books) * 1e8, torch.stack(trades) * 1e8
