"""Shared SEMD quantile-vector -> NTK pipeline for the Richardson / Lanczos cluster jobs.

Conventions (project 'quantile' / std_norm):
  features : SEMD quantile vectors, NQ bins (energy-weighted pairwise-angle inverse-CDF)
  preprocess: standardize columns, then UNIT-NORMALIZE rows  (std_norm)
  kernel   : depth-DEPTH ReLU arc-cosine NTK on the unit-norm feature Gram
Everything env-overridable: NQ, NTK_DEPTH.
"""
import os
import numpy as np

NQ    = int(os.environ.get("NQ", 1024))
DEPTH = int(os.environ.get("NTK_DEPTH", 3))


def load_events(path, n=None):
    """Parse '# event'-delimited ASCII (rows 'E px py pz id') -> list of (n,4) arrays."""
    ev, cur = [], []
    with open(path) as f:
        for line in f:
            if line.startswith('#'):
                if 'event' in line and cur:
                    ev.append(np.array(cur, float)); cur = []
                    if n is not None and len(ev) >= n:
                        return ev
                continue
            p = line.split()
            if len(p) >= 4:
                cur.append([float(x) for x in p[:4]])
    if cur and (n is None or len(ev) < n):
        ev.append(np.array(cur, float))
    return ev


def quantile_vectors(events, nq=NQ):
    """SEMD quantile vectors: inverse-CDF of the energy-weighted pairwise-angle distribution."""
    qg = (np.arange(nq) + 0.5) / nq
    Q = np.zeros((len(events), nq))
    for i, ev in enumerate(events):
        ev = np.asarray(ev, float); p = ev[:, 1:4]; E = ev[:, 0]
        nr = np.linalg.norm(p, axis=1); g = nr > 1e-12; p, E, nr = p[g], E[g], nr[g]
        if len(E) < 2:
            continue
        z = E / E.sum(); cos = np.clip((p @ p.T) / np.outer(nr, nr), -1, 1)
        iu = np.triu_indices(len(z), 1)
        th = np.arccos(cos)[iu]; wt = np.outer(z, z)[iu]; wt = wt / wt.sum()
        o = np.argsort(th); th, wt = th[o], wt[o]; c = np.cumsum(wt)
        Q[i] = th[np.clip(np.searchsorted(c, qg, 'left'), 0, len(th) - 1)]
    return Q


def preprocess(Q):
    """std_norm: standardize columns, drop dead columns, unit-normalize rows."""
    Z = (Q - Q.mean(0)) / np.maximum(Q.std(0), 1e-12)
    Z = Z[:, np.all(np.isfinite(Z), 0)]
    return Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)


def ntk_gram(X, depth=DEPTH, dtype=np.float64):
    """depth-L ReLU arc-cosine NTK Gram on unit-norm feature rows X."""
    X = X.astype(dtype)
    C = np.clip(X @ X.T, -1, 1)
    S = C.copy(); T = C.copy()
    for _ in range(depth):
        ac = np.arccos(np.clip(S, -1, 1)); k0 = (np.pi - ac) / np.pi
        k1 = (np.sqrt(np.clip(1 - S**2, 0, None)) + S * (np.pi - ac)) / np.pi
        T = k1 + T * k0; S = k1
    return T


def full_eigvals(K):
    """ALL eigenvalues (descending). GPU float64 -> GPU float32 -> CPU float64."""
    import time
    n = K.shape[0]
    try:
        import torch
        if torch.cuda.is_available():
            for dt in (torch.float64, torch.float32):
                try:
                    t = time.time()
                    Kt = torch.as_tensor(K, device='cuda', dtype=dt)
                    w = torch.linalg.eigvalsh(Kt).cpu().numpy().astype(np.float64)
                    del Kt; torch.cuda.empty_cache()
                    print(f"[eig] GPU eigvalsh {n}x{n} {dt} ({time.time()-t:.0f}s)", flush=True)
                    return np.sort(w)[::-1]
                except RuntimeError as e:
                    torch.cuda.empty_cache(); print(f"[eig] GPU {dt} OOM/err: {e}", flush=True)
    except Exception as e:
        print(f"[eig] no GPU ({e}); CPU", flush=True)
    t = time.time(); w = np.linalg.eigvalsh(K.astype(np.float64))
    print(f"[eig] CPU eigvalsh {n}x{n} ({time.time()-t:.0f}s)", flush=True)
    return np.sort(w)[::-1]


def gram_from_subset(Qraw, idx, depth=DEPTH):
    """raw quantile vectors + row indices -> NTK Gram (standardize on the SUBSET)."""
    return ntk_gram(preprocess(Qraw[idx]), depth)
