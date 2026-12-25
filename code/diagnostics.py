"""Diagnostics of the training pipeline.
  gradcheck : autograd vs central finite differences through the unrolled QP
  align     : surrogate vs exact QP on several alpha panels (accounting/timing/scaling/constraints)
"""
import sys, json, warnings, numpy as np, torch
warnings.filterwarnings("ignore")
from src.cache import get_cache
from src.data import split_rows
from src.models import UnrolledQP, sharpe_t
C = get_cache(); P = C["P"]; a, b = split_rows(P.dates, "train")
mode = sys.argv[1]
if mode == "gradcheck":
    torch.set_num_threads(8)
    lo, hi = a + 300, a + 360
    S = UnrolledQP(C, lo, hi, K=60)
    def f(w):
        sc = S.cs_norm_t(S.F @ w, S.act); p, bk, tr = S.run(sc)
        return p.mean() / 1e3, p   # mean daily net P&L (EUR k): smooth-ish target
    for wname, w0 in [("M0", [.5, .25, .15, .1] + [0] * 7), ("TA", [.15, .05, .5, .3] + [0] * 7)]:
        w = torch.tensor(w0, dtype=torch.float64, requires_grad=True)
        val, p = f(w); val.backward(); g = w.grad.numpy()
        fd = []
        for k in range(11):
            for eps in (1e-3,):
                e = np.zeros(11); e[k] = eps
                with torch.no_grad():
                    fp = f(torch.tensor(np.array(w0) + e))[0].item(); fm = f(torch.tensor(np.array(w0) - e))[0].item()
                fd.append((fp - fm) / (2 * eps))
        fd = np.array(fd)
        print(f"[{wname}] autograd {np.round(g,3)}\n      finite-d {np.round(fd,3)}\n      corr {np.corrcoef(g,fd)[0,1]:.3f}  rel err {np.linalg.norm(g-fd)/np.linalg.norm(fd):.3f}")
elif mode == "align":
    torch.set_num_threads(8)
    S = UnrolledQP(C, a, b, K=60)
    for rid, src in [("E001_M0r", None), ("E002_M1_all", "results/alphas/M1_all.npy"), ("E005_M2_all_m1_s0", "results/alphas/M2_all_m1_s0.npy"), ("E003_M1_raw", "results/alphas/M1_raw.npy")]:
        al = C["m0_alpha"] if src is None else np.load(src)
        E = np.load(f"results/runs/{rid}.npz")
        with torch.no_grad():
            p, bk, tr = S.run(torch.tensor(np.nan_to_num(al[a - 1:b]), dtype=torch.float64))
        p = p.numpy(); ep = E["pnl"][a:b]
        sr = lambda x: x.mean() / x.std() * np.sqrt(252)
        print(f"{rid:20s} corr {np.corrcoef(p, ep)[0,1]:.3f} | SR surr {sr(p):+.2f} exact {sr(ep):+.2f} | book {bk.mean()/1e6:.0f} vs {E['book'][a:b].mean()/1e6:.0f} | trade {tr.mean()/1e6:.2f} vs {E['tradesize'][a:b].mean()/1e6:.2f} | net {p.sum()/1e6:+.2f} vs {ep.sum()/1e6:+.2f}")
