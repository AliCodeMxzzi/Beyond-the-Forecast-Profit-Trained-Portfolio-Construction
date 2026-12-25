"""M2 / M3: train the signal map end-to-end through the unrolled differentiable QP on net trading Sharpe.

M2: parameters = feature weights w only (same information, same output normalisation, same execution as M1).
M3: M2 + trading-policy parameters:  alpha_eff = exp(s0 + s'state_t) * score,  no-trade band multiplier
    exp(g * z(log tcost)) per name. state_t = [market 21d vol, cross-sectional 5d dispersion] z-scored on
    the training window only. These learn *when not to trade* (globally, by state, and by name cost).
Training uses random 200-day windows inside the train split (chronological, no shuffling of days inside a
window), 40-day warm-up excluded from the loss, objective = -Sharpe(net daily P&L).
usage: python train_m2.py <tag> --feats all|raw --init m0|m1|eq --seed 0 [--m3]
"""
import argparse, json, os, time, warnings, numpy as np, torch
warnings.filterwarnings("ignore")
from src.cache import get_cache
from src.data import split_rows
from src.models import UnrolledQP, sharpe_t
from src.features import cs_norm
from src.registry import log

ap = argparse.ArgumentParser()
ap.add_argument("tag"); ap.add_argument("--feats", default="all"); ap.add_argument("--init", default="m0")
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--m3", action="store_true")
ap.add_argument("--steps", type=int, default=60); ap.add_argument("--win", type=int, default=200)
ap.add_argument("--lr", type=float, default=0.05); ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--K", type=int, default=60)
ap.add_argument("--book_floor", type=float, default=0.0, help="EUR M; penalise mean book below it")
A = ap.parse_args()
torch.set_num_threads(A.threads); torch.manual_seed(A.seed); rng = np.random.default_rng(A.seed)
C = get_cache(); P = C["P"]; names = C["fnames"]
RAW = [k for k in names if k not in ("rev", "rec", "val", "mom")]
fn = names if A.feats == "all" else RAW
cols = [names.index(k) for k in fn]
C = dict(C); C["F"] = C["F"][..., cols]
a, b = split_rows(P.dates, "train")

# market-state variables (known at close t), standardised with train-window moments only
R = P.ret
mvol = np.sqrt(np.convolve(C["mkt"] ** 2, np.ones(21) / 21, "full")[:len(R)])
disp = np.array([R[max(0, t - 4):t + 1][:, P.active[t]].sum(0).std() if P.active[t].sum() > 10 else 0 for t in range(len(R))])
state = np.stack([mvol, disp], 1)
st_mu, st_sd = state[a:b].mean(0), state[a:b].std(0)
state = (state - st_mu) / st_sd
tcz = np.log(P.tcost_exec); tcz = (tcz - tcz[a:b][P.active[a:b]].mean()) / tcz[a:b][P.active[a:b]].std()

w0 = {"m0": np.array([.5, .25, .15, .1] + [0] * (len(names) - 4))[cols] if A.feats == "all" else None,
      "eq": np.ones(len(fn)) / len(fn)}
if A.init == "m1":
    w0["m1"] = np.array(json.load(open(f"results/M1_{A.feats}.json"))["w"])
init = w0[A.init] if w0.get(A.init) is not None else np.ones(len(fn)) / len(fn)
init = init / np.linalg.norm(init)
dt = torch.float64
w = torch.tensor(init, dtype=dt, requires_grad=True)
s0 = torch.zeros(1, dtype=dt, requires_grad=True); sv = torch.zeros(2, dtype=dt, requires_grad=True)
gcost = torch.zeros(1, dtype=dt, requires_grad=True)
params = [w] + ([s0, sv, gcost] if A.m3 else [])
opt = torch.optim.Adam(params, lr=A.lr)


def policy_inputs(S, lo, hi):
    """score, scale, band multiplier for a simulator covering trade rows lo..hi."""
    sc = S.cs_norm_t(S.F @ w, S.act)
    if not A.m3:
        return sc, None, None
    stt = torch.tensor(state[lo - 1:hi - 1], dtype=dt)          # state known at close t-1
    scale = torch.exp(s0 + stt @ sv)
    band = torch.exp(gcost * torch.tensor(tcz[lo:hi], dtype=dt))
    return sc, scale, band

hist = []; t_start = time.time(); WARM = 40
for step in range(A.steps):
    lo = int(rng.integers(a, b - A.win)); hi = lo + A.win
    S = UnrolledQP(C, lo, hi, K=A.K, dtype=dt)
    sc, scale, band = policy_inputs(S, lo, hi)
    p, bk, tr = S.run(sc, scale=scale, band_mult=band)
    loss = -sharpe_t(p[WARM:])
    if A.book_floor > 0:
        loss = loss + 5.0 * torch.relu(1 - bk[WARM:].mean() / (A.book_floor * 1e6)) ** 2
    opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        w /= w.norm()
    hist.append(dict(step=step, lo=lo, sharpe=sharpe_t(p[WARM:]).item(), book=bk[WARM:].mean().item() / 1e6,
                     trade=tr[WARM:].mean().item() / 1e6, w=w.detach().numpy().round(3).tolist(),
                     s0=s0.item(), sv=sv.detach().numpy().round(3).tolist(), g=gcost.item()))
    print(f"[{A.tag}] step {step} win@{lo} SR {sharpe_t(p[WARM:]).item():+.2f} book {hist[-1]['book']:.0f}M trade {hist[-1]['trade']:.1f}M "
          f"s0 {s0.item():+.2f} sv {sv.detach().numpy().round(2)} g {gcost.item():+.2f} ({time.time()-t_start:.0f}s)", flush=True)

# full train-period surrogate evaluation of the final parameters
with torch.no_grad():
    S = UnrolledQP(C, a, b, K=A.K, dtype=dt)
    sc, scale, band = policy_inputs(S, a, b)
    p, bk, tr = S.run(sc, scale=scale, band_mult=band)
    tr_sharpe = sharpe_t(p[WARM:]).item()
print(f"[{A.tag}] FINAL train surrogate SR {tr_sharpe:+.3f} book {bk.mean()/1e6:.1f}M trade {tr.mean()/1e6:.2f}M w={dict(zip(fn, w.detach().numpy().round(3)))}")

# export full-panel alpha (score x scale) and band multiplier for the exact QP backtest
wf = w.detach().numpy()
score = cs_norm(np.einsum("tnk,k->tn", C["F"], wf), P.active)
out = dict(tag=A.tag, feats=fn, w=wf.tolist(), m3=A.m3, s0=s0.item(), sv=sv.detach().numpy().tolist(), g=gcost.item(),
           st_mu=st_mu.tolist(), st_sd=st_sd.tolist(), train_surrogate_sharpe=tr_sharpe, hist=hist, args=vars(A))
if A.m3:
    scale_full = np.exp(s0.item() + state @ sv.detach().numpy())          # row t: known at close t
    score = score * scale_full[:, None]
    np.save(f"results/alphas/{A.tag}_band.npy", np.exp(gcost.item() * np.nan_to_num(tcz)).astype(np.float32))
np.save(f"results/alphas/{A.tag}.npy", score.astype(np.float32))
json.dump(out, open(f"results/{A.tag}.json", "w"), default=float)
log(id=A.tag, model="M3" if A.m3 else "M2", stage="train", description=f"unrolled-QP Sharpe training feats={A.feats} init={A.init}",
    objective="net Sharpe (surrogate)", selection="", params={k: v for k, v in out.items() if k not in ("hist",)},
    metrics={"train_surrogate_sharpe": tr_sharpe})
