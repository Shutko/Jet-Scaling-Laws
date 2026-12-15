"""Lazy-regime NN learning curve, ensemble-averaged (low-noise), on the one-splitting samples.

Lazy regime: wide depth-L NTK-parametrized ReLU MLP, full-batch GD (NO momentum), trained to
interpolation (ridgeless), with the init prediction subtracted. Averaging over an ensemble of
inits kills the init variance; resampling the train/test split gives honest error bars. A KRR
reference (the infinite-width lazy limit) is computed alongside for free.

Features: SEMD quantile vectors (reuses quantile_spectrum_common: std_norm preprocessing).

Output CSV (<label>_<target>_nn_lazy.csv), one row per train size n:
    n, nn_ens_mse, nn_ens_std, nn_member_mse, nn_member_std, krr_mse, krr_std, train_mse
  nn_ens_*   = loss of the ENSEMBLE-AVERAGED predictor (the clean curve), mean/std over resamples
  nn_member_*= typical single-net loss, mean/std over nets*resamples
  krr_*      = infinite-width KRR reference

Usage:
  python nn_lazy_curve.py --path events_uu_1emit_fix.txt --label uu_1emit --target cparam
Env knobs: NQ NTK_DEPTH NN_DEPTH NN_WIDTH NN_ENSEMBLE NN_RESAMPLE NN_EPOCHS NN_LR NN_TOL NTEST LC_SIZES SCAN_N
"""
import argparse, os, time
import numpy as np, pandas as pd, torch, torch.nn as nn
import quantile_spectrum_common as Q          # load_events, quantile_vectors, preprocess, NTK_DEPTH

DEPTH  = int(os.environ.get("NN_DEPTH", Q.DEPTH))     # NN depth = NTK depth by default
WIDTH  = int(os.environ.get("NN_WIDTH", 2048))
ENS    = int(os.environ.get("NN_ENSEMBLE", 10))
RESAMP = int(os.environ.get("NN_RESAMPLE", 4))
EPOCHS = int(os.environ.get("NN_EPOCHS", 20000))
LR     = float(os.environ.get("NN_LR", 40.0))
TOL    = float(os.environ.get("NN_TOL", 2e-4))
NTEST  = int(os.environ.get("NTEST", 2000))
N      = int(os.environ.get("SCAN_N", 20000))
DO_KRR = int(os.environ.get("DO_KRR", 1))            # 0 -> skip the (slow, CPU) KRR reference
SIZES  = np.array([int(s) for s in os.environ.get("LC_SIZES", "100,200,400,800,1600,3200").split(",")])
dev = torch.device("cuda" if torch.cuda.is_available()
                   else "mps" if torch.backends.mps.is_available() else "cpu")


def thrust(ev):
    p = ev[:, 1:4]; nr = np.linalg.norm(p, axis=1); p = p[nr > 1e-10]; nr = nr[nr > 1e-10]
    den = nr.sum(); best = 0.
    for i in range(len(p)): best = max(best, np.abs(p @ (p[i]/nr[i])).sum()/den)
    return best
def cparam(ev):
    p = ev[:, 1:4]; nr = np.linalg.norm(p, axis=1); g = nr > 1e-12; p, nr = p[g], nr[g]
    L = np.einsum('ia,ib->ab', p, p/nr[:, None])/nr.sum(); l = np.linalg.eigvalsh(L)
    return 3*(l[0]*l[1] + l[0]*l[2] + l[1]*l[2])
TF = {"thrust": thrust, "cparam": cparam}


def ntk_block(C, depth=DEPTH):                 # pointwise arccos NTK on any correlation block
    C = np.clip(C, -1, 1); S = C.copy(); T = C.copy()
    for _ in range(depth):
        ac = np.arccos(np.clip(S, -1, 1)); k0 = (np.pi - ac)/np.pi
        k1 = (np.sqrt(np.clip(1 - S**2, 0, None)) + S*(np.pi - ac))/np.pi; T = k1 + T*k0; S = k1
    return T

def krr_pred(Xn, tr, te, yv):                  # infinite-width KRR reference (ridgeless)
    mu, sd = yv[tr].mean(), yv[tr].std() + 1e-12
    Ktr = ntk_block(Xn[tr] @ Xn[tr].T); Kte = ntk_block(Xn[te] @ Xn[tr].T)
    a = np.linalg.solve(Ktr + 1e-10*np.eye(len(tr)), (yv[tr]-mu)/sd)
    return Kte @ a


class NTKMLP(nn.Module):                        # depth-DEPTH, NTK parametrization, no bias
    def __init__(self, din, width, seed):
        super().__init__(); g = torch.Generator().manual_seed(seed)
        dims = [din] + [width]*DEPTH
        self.Ws = nn.ParameterList([nn.Parameter(torch.randn(dims[i], dims[i+1], generator=g)) for i in range(DEPTH)])
        self.wout = nn.Parameter(torch.randn(width, 1, generator=g)); self.width = width
    def forward(self, x):
        h = x
        for W in self.Ws: h = torch.relu((2.0/h.shape[1])**0.5 * (h @ W))
        return (h @ self.wout) / self.width**0.5

def nn_predict(Xt, tr, te, yv, seed):           # lazy: GD to interpolation, init-subtracted
    mu, sd = yv[tr].mean(), yv[tr].std() + 1e-12
    ytr = torch.tensor((yv[tr]-mu)/sd, dtype=torch.float32, device=dev).view(-1, 1)
    net = NTKMLP(Xt.shape[1], WIDTH, seed).to(dev)
    opt = torch.optim.SGD(net.parameters(), lr=LR)            # plain GD, no momentum
    Xtr, Xte = Xt[tr], Xt[te]; f0 = net(Xte).detach(); last = 1.0
    for ep in range(EPOCHS):
        opt.zero_grad(); loss = ((net(Xtr)-ytr)**2).mean(); loss.backward(); opt.step()
        last = loss.item()
        if last < TOL: break
    return (net(Xte).detach()-f0).cpu().numpy().ravel(), last


def run(label, path, target):
    ev = [np.asarray(e) for e in Q.load_events(path, N) if np.asarray(e).shape[0] >= 2]
    Xn = Q.preprocess(Q.quantile_vectors(ev)); Xt = torch.tensor(Xn, dtype=torch.float32, device=dev)
    y = np.array([TF[target](e) for e in ev], float); nrows = len(ev)
    sizes = SIZES[SIZES <= nrows - NTEST]
    print(f"[{label}/{target}] {nrows} ev  NQ={Q.NQ} depth={DEPTH} width={WIDTH} ens={ENS} resamp={RESAMP}  dev={dev}", flush=True)
    rows = []
    for n in sizes:
        t0 = time.time(); ens_mse, member_mse, krr_mse, tls = [], [], [], []
        for rs in range(RESAMP):
            perm = np.random.default_rng(100 + rs).permutation(nrows)
            te, tr = perm[:NTEST], perm[NTEST:NTEST+n]
            mu, sd = y[tr].mean(), y[tr].std() + 1e-12; yte = (y[te]-mu)/sd
            if DO_KRR:
                krr_mse.append(float(np.mean((krr_pred(Xn, tr, te, y) - yte)**2)))
            preds = []
            for e in range(ENS):
                p, last = nn_predict(Xt, tr, te, y, seed=1000*rs + e); preds.append(p); tls.append(last)
            P = np.vstack(preds)
            ens_mse.append(float(np.mean((P.mean(0) - yte)**2)))                 # ensemble-averaged predictor
            member_mse += [float(np.mean((p - yte)**2)) for p in preds]          # per-net
        rows.append(dict(n=int(n),
                         nn_ens_mse=np.mean(ens_mse),     nn_ens_std=np.std(ens_mse),
                         nn_member_mse=np.mean(member_mse), nn_member_std=np.std(member_mse),
                         krr_mse=(np.mean(krr_mse) if DO_KRR else np.nan),
                         krr_std=(np.std(krr_mse) if DO_KRR else np.nan),
                         train_mse=np.mean(tls)))
        out = f"{label}_{target}_nn_lazy.csv"; pd.DataFrame(rows).to_csv(out, index=False)   # save after each size (survive timeouts)
        krr_str = f"KRR={rows[-1]['krr_mse']:.3e}  " if DO_KRR else ""
        print(f"  n={n:5d}: NN(ens)={rows[-1]['nn_ens_mse']:.3e}+/-{rows[-1]['nn_ens_std']:.1e}  "
              f"{krr_str}train={rows[-1]['train_mse']:.1e}  ({time.time()-t0:.0f}s)  [{len(rows)} rows saved]", flush=True)
    print(f"[{label}/{target}] wrote {out}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", required=True); ap.add_argument("--label", required=True)
    ap.add_argument("--target", required=True, choices=list(TF))
    a = ap.parse_args(); run(a.label, a.path, a.target)
