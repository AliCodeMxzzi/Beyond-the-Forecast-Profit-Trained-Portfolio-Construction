"""Instrumented policy training through the unrolled differentiable QP (v2).

Policy: alpha_t = exp(log_scale) * cs_norm(F_{t-1} @ w)   (log_scale learned only with --learn_scale)
Options
  --feats    four | all | raw | raw2          (four = HW3's rev/rec/val/mom only)
  --synth R  append a synthetic oracle feature with IC ~= R to next-executable return (recovery test)
  --init     m0 | ta | eq | m1
  --opt      adam | nm   (nm = Nelder-Mead, derivative-free, full train window)
  --window   0 = full train window (deterministic); N = random N-day windows
  --objective sharpe | utility   (utility = ann. mean - 0.5*gamma*ann. var, EUR M, gamma=1)
  --cost     on | off | curriculum   (off: no cost in optimizer nor P&L; curriculum: both ramp 0->1 over
             the first 60% of steps)
Per step it logs book, turnover, gross P&L, cost, net P&L, Sharpe, gradient norm and parameters.
"""
import argparse, json, pickle, time, warnings, numpy as np, torch
from scipy.optimize import minimize
warnings.filterwarnings("ignore")
from src.cache import get_cache
from src.data import split_rows
from src.models import UnrolledQP, sharpe_t
from src.features import cs_norm
from src.registry import log

ap = argparse.ArgumentParser()
ap.add_argument("tag"); ap.add_argument("--feats", default="four"); ap.add_argument("--synth", type=float, default=0.0); ap.add_argument("--synth_h", type=int, default=1)
ap.add_argument("--init", default="ta"); ap.add_argument("--opt", default="adam"); ap.add_argument("--window", type=int, default=0)
ap.add_argument("--objective", default="sharpe"); ap.add_argument("--cost", default="on")
ap.add_argument("--learn_scale", action="store_true"); ap.add_argument("--state", action="store_true"); ap.add_argument("--book_target", type=float, default=0.0, help="EUR M; two-sided penalty 5*(book/target-1)^2"); ap.add_argument("--steps", type=int, default=30)
ap.add_argument("--lr", type=float, default=0.05); ap.add_argument("--K", type=int, default=40)
ap.add_argument("--threads", type=int, default=3); ap.add_argument("--seed", type=int, default=0)
A = ap.parse_args()
torch.set_num_threads(A.threads); torch.manual_seed(A.seed); rng = np.random.default_rng(A.seed)
C = dict(get_cache()); P = C["P"]; names = C["fnames"]
a, b = split_rows(P.dates, "train")

if A.feats in ("raw2", "raw2_nosize"):
    F, fn = pickle.load(open("results/raw2.pkl", "rb"))
    if A.feats == "raw2_nosize":
        keep = [i for i, f in enumerate(fn) if f not in ("log_cap", "vol21")]
        F = F[..., keep]; fn = [fn[i] for i in keep]
else:
    sel = {"four": ["rev", "rec", "val", "mom"], "four_x": ["rev", "rec", "val", "mom", "ind_mom5"], "all": names,
           "raw": [k for k in names if k not in ("rev", "rec", "val", "mom")]}[A.feats]
    F = C["F"][..., [names.index(k) for k in sel]]; fn = list(sel)
if A.synth > 0:   # oracle: corr ~ synth with the first executable return (row t+2) for feature row t
    Rz = np.zeros_like(P.ret); H = A.synth_h
    cR = np.vstack([np.zeros((1, P.ret.shape[1])), np.cumsum(P.ret, 0)])
    for t in range(len(P.ret) - 1 - H):
        Rz[t] = cR[t + 2 + H] - cR[t + 2]          # sum of returns rows t+2 .. t+1+H
    Rz = cs_norm(Rz, P.active, passes=1, clip=10)
    eps = cs_norm(np.random.default_rng(123).standard_normal(P.ret.shape), P.active, passes=1, clip=10)
    orc = cs_norm(A.synth * Rz + np.sqrt(1 - A.synth ** 2) * eps, P.active)
    F = np.concatenate([F, orc[..., None].astype(F.dtype)], -1); fn = fn + ["ORACLE"]
C["F"] = F
k = len(fn)
base = {"rev": .5, "rec": .25, "val": .15, "mom": .1}; ta = {"rev": .15, "rec": .05, "val": .5, "mom": .3}
if A.init in ("m0", "ta"):
    d = base if A.init == "m0" else ta
    init = np.array([d.get(f, 0.0) for f in fn])
    if not init.any():  # raw2: map to raw analogues
        m = {"ret_2_5": -.25, "ret_6_21": -.25, "rec_sum45": .25, "log_mtbv": .15, "ret_127_252": .05, "ret_64_126": .05} if A.init == "m0" else \
            {"ret_2_5": -.075, "ret_6_21": -.075, "rec_sum45": .05, "log_mtbv": .5, "ret_127_252": .15, "ret_64_126": .15}
        init = np.array([m.get(f, 0.0) for f in fn])
elif A.init == "m1":
    init = np.array(json.load(open(f"results/M1_{A.feats}.json"))["w"])
else:
    init = np.ones(k) / k
init = init / np.linalg.norm(init)
dt = torch.float64
w = torch.tensor(init, dtype=dt, requires_grad=True)
ls = torch.zeros(1, dtype=dt, requires_grad=A.learn_scale)
cst = torch.zeros(2, dtype=dt, requires_grad=A.state)
if A.state:
    ST = pickle.load(open("results/state.pkl", "rb")); ST = (ST - ST[a:b].mean(0)) / ST[a:b].std(0)
else:
    ST = np.zeros((len(P.dates), 2))
params = [w] + ([ls] if A.learn_scale else []) + ([cst] if A.state else [])

sims = {}
def sim(lo, hi, K):
    key = (lo, hi, K)
    if key not in sims:
        if len(sims) > (0 if A.window else 1): sims.clear()
        sims[key] = UnrolledQP(C, lo, hi, K=K, dtype=dt)
    return sims[key]

def evaluate(wv, lsv, lo, hi, K, cm, grad=False):
    S = sim(lo, hi, K); S.penalty_mult = cm; S.charge_mult = cm
    stt = torch.tensor(ST[lo - 1:hi], dtype=dt)
    sc = S.cs_norm_t(S.F @ wv, S.act) * torch.exp(lsv + stt @ cst)[:, None]
    p, bk, tr = S.run(sc)
    WARM = 40 if hi - lo < 400 else 20
    pn = p[WARM:]
    if A.objective == "sharpe":
        obj = sharpe_t(pn)
    else:
        obj = pn.mean() * 252 / 1e6 - 0.5 * (pn.var() * 252 / 1e12)
    stats = dict(book_t=bk[WARM:].mean(), book=bk[WARM:].mean().item() / 1e6, trade=tr[WARM:].mean().item() / 1e6,
                 gross=S.last_gross[WARM:].sum().item() / 1e6, cost=S.last_cost[WARM:].sum().item() / 1e6,
                 net=pn.sum().item() / 1e6, sharpe=sharpe_t(pn).item(),
                 gross_sharpe=sharpe_t(S.last_gross[WARM:]).item())
    return obj, stats

def cost_mult(step, total):
    if A.cost == "off": return 0.0
    if A.cost == "curriculum": return min(1.0, step / (0.6 * total))
    return 1.0

hist = []; t0 = time.time()
if A.opt == "adam":
    opt = torch.optim.Adam(params, lr=A.lr)
    for step in range(A.steps):
        if A.window:
            lo = int(rng.integers(a, b - A.window)); hi = lo + A.window
        else:
            lo, hi = a, b
        cm = cost_mult(step, A.steps)
        obj, st = evaluate(w, ls, lo, hi, A.K, cm)
        loss = -obj
        if A.book_target > 0:
            loss = loss + 5.0 * (st["book_t"] / (A.book_target * 1e6) - 1) ** 2
        opt.zero_grad(); loss.backward()
        gn = float(torch.cat([p_.grad.flatten() for p_ in params]).norm())
        opt.step()
        with torch.no_grad(): w /= w.norm()
        st.pop("book_t")
        st.update(step=step, lo=lo, obj=obj.item(), cost_mult=cm, grad_norm=gn,
                  w=w.detach().numpy().round(3).tolist(), log_scale=ls.item())
        hist.append(st)
        print(f"[{A.tag}] {step:3d} cm={cm:.2f} obj {obj.item():+.3f} SR {st['sharpe']:+.2f} grossSR {st['gross_sharpe']:+.2f} "
              f"book {st['book']:.0f} trade {st['trade']:.2f} gross {st['gross']:+.2f} cost {st['cost']:.2f} net {st['net']:+.2f} "
              f"|g| {gn:.3f} ls {ls.item():+.2f} w {np.round(w.detach().numpy(),2)} ({time.time()-t0:.0f}s)", flush=True)
else:  # Nelder-Mead on the full window, derivative-free
    x0 = np.r_[init, [0.0] if A.learn_scale else [], [0.0, 0.0] if A.state else []]
    def f(x):
        wv = torch.tensor(x[:k] / max(np.linalg.norm(x[:k]), 1e-9), dtype=dt)
        lsv = torch.tensor([x[k]] if A.learn_scale else [0.0], dtype=dt)
        if A.state:
            with torch.no_grad(): cst[:] = torch.tensor(x[-2:], dtype=dt)
        with torch.no_grad():
            obj, st = evaluate(wv, lsv, a, b, A.K, cost_mult(A.steps, A.steps))
        st.update(step=len(hist), obj=obj.item(), w=np.round(x[:k] / np.linalg.norm(x[:k]), 3).tolist(),
                  log_scale=float(x[k]) if A.learn_scale else 0.0, c_state=[float(v) for v in x[-2:]] if A.state else [0, 0])
        st.pop("book_t", None); hist.append(st)
        print(f"[{A.tag}] c {np.round(cst.detach().numpy(),2)} eval {len(hist):3d} obj {obj.item():+.3f} SR {st['sharpe']:+.2f} book {st['book']:.0f} "
              f"trade {st['trade']:.2f} gross {st['gross']:+.2f} cost {st['cost']:.2f} w {st['w']} ls {st['log_scale']:+.2f} ({time.time()-t0:.0f}s)", flush=True)
        return -obj.item()
    simplex = [x0] + [x0 + 0.3 * np.eye(len(x0))[i] for i in range(len(x0))]
    r = minimize(f, x0, method="Nelder-Mead", options=dict(maxfev=A.steps, initial_simplex=np.array(simplex), xatol=1e-3, fatol=1e-4))
    best = min(hist, key=lambda h: -h["obj"])
    with torch.no_grad():
        w[:] = torch.tensor(best["w"], dtype=dt); ls[:] = best["log_scale"]; cst[:] = torch.tensor(best["c_state"], dtype=dt)

# final full-train evaluation, K=60, true costs
with torch.no_grad():
    obj, st = evaluate(w, ls, a, b, 60, 1.0)
st.pop("book_t", None)
print(f"[{A.tag}] FINAL full-train K=60 true costs: {json.dumps({k_: round(v, 3) for k_, v in st.items()})} w={dict(zip(fn, w.detach().numpy().round(3)))} ls={ls.item():+.3f} c_state={cst.detach().numpy().round(3).tolist()}")
wf = w.detach().numpy()
score = cs_norm(np.einsum("tnk,k->tn", F, wf), P.active) * np.exp(ls.item() + ST @ cst.detach().numpy())[:, None]
if "ORACLE" not in fn:
    np.save(f"results/alphas/{A.tag}.npy", score.astype(np.float32))
json.dump(dict(tag=A.tag, feats=fn, w=wf.tolist(), log_scale=ls.item(), c_state=cst.detach().numpy().tolist(), final=st, hist=hist, args=vars(A)),
          open(f"results/{A.tag}.json", "w"), default=float)
log(id=A.tag, model="policy-v2", stage="train", description=f"feats={A.feats} synth={A.synth} init={A.init} opt={A.opt} "
    f"window={A.window} obj={A.objective} cost={A.cost} learn_scale={A.learn_scale}", objective=A.objective,
    params=dict(w=dict(zip(fn, wf.round(4).tolist())), log_scale=ls.item()), metrics=st)
