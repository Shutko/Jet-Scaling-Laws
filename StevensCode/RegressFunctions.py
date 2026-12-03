import numpy as np
import torch
from scipy.optimize import curve_fit, brentq
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from scipy.sparse.linalg import LinearOperator, eigsh






def ridge_fit(X_train, y_train, X_test, λ=1e-8, center=False, y_mean=None, kernel=None):
    X = torch.tensor(X_train, dtype=torch.float64)
    Xt = torch.tensor(X_test, dtype=torch.float64)
    y = torch.tensor(y_train, dtype=torch.float64)
    P, N  = X.shape[0], X.shape[1]
    if center and y_mean is None:
        y_mean = y.mean() 
    y_mean = y_mean if center else 0.0 
    y = y - y_mean
    ## Kernel Regression ## 
    if kernel=="NTK": 
        A = ntk(X, X) + λ * P * torch.eye(P, dtype=torch.float64)
        return (ntk(Xt, X) @ torch.linalg.solve(A, y) + y_mean).numpy()
    ## Linear Regression ## 
    if λ==0: 
        w = torch.linalg.lstsq(X, y).solution
    elif P < N:  # Overparam
        A = X @ X.T + λ * P * torch.eye(P, dtype=torch.float64)
        w = X.T @ torch.linalg.solve(A, y)
    elif P >= N: # Underparam
        XtX = X.T @ X + λ * P * torch.eye(N, dtype=torch.float64)
        w = torch.linalg.solve(XtX, X.T @ y)
    return (torch.tensor(X_test, dtype=torch.float64) @ w + y_mean).numpy()



def run_regression_sweep(X, y, train_sizes, λ=1e-8, n_repeats=250, test_size=0.2, w_true=None, 
                         filter_zero_var=False, center=False, scale=False, kern=None, depth=1, dev=None):
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    X, y = np.array(X), np.array(y)
    idx = np.random.default_rng(42).permutation(len(X))
    X, y = X[idx], y[idx]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
    y_global_mean = y_train.mean() if center else None
    if filter_zero_var:
        mask = np.std(X_train, axis=0) > 1e-10
        X_train, X_test = X_train[:, mask], X_test[:, mask]
        if w_true is not None:
            w_true = np.asarray(w_true)[mask]

    if center or scale:
        scaler = StandardScaler(with_mean=center, with_std=scale)
        X_train_s = scaler.fit_transform(X_train)
        X_test_s  = scaler.transform(X_test)
    else:
        X_train_s, X_test_s = X_train, X_test
    X_train_s = X_train_s / np.linalg.norm(X_train_s, axis=1, keepdims=True)   # unit sphere, as in preprocess
    X_test_s  = X_test_s  / np.linalg.norm(X_test_s,  axis=1, keepdims=True)
    if w_true is not None: 
        w_true = np.asarray(w_true)
        y_true_test = X_test @ w_true 
########## Define NTK kernel  ################
    if kern == "NTK":
        print(X_train_s.shape, X_test_s.shape, f"{8*len(X_train_s)**2/1e9:.1f} GB per train Gram")
        Xtr_t = torch.tensor(X_train_s, dtype=torch.float64, device=dev)
        Xte_t = torch.tensor(X_test_s,  dtype=torch.float64, device=dev)
        # G_tr = ntk(Xtr_t, Xtr_t)
        # G_te = ntk(Xte_t, Xtr_t)
##############################################
    losses, stds = [], []
    for n in train_sizes:
        # n_reps = min(n_repeats, max(50, 50_000 // n))  # fewer repeats at large n
        ls = []
        reps = n_repeats(n) if callable(n_repeats) else n_repeats
        for s in range(reps):
            sub_idx = np.random.default_rng(s).choice(len(X_train_s), n, replace=False)
            # y_pred = ridge_fit(X_train_s[sub_idx], y_train[sub_idx], X_test_s, λ, center=center, y_mean=y_global_mean, kernel=kern)
################################################################
            if kern == "NTK":
                s_ = torch.as_tensor(sub_idx, device=dev)
                Ktr, Kte = ntk(Xtr_t[s_], Xtr_t[s_], depth), ntk(Xte_t, Xtr_t[s_], depth)
                Ktr.diagonal().add_(λ * n)
                ym = y_global_mean if center else 0.0
                yt = torch.tensor(y_train[sub_idx] - ym, dtype=torch.float64, device=dev)
                y_pred = (Kte @ torch.linalg.solve(Ktr, yt)).cpu().numpy() + ym 
                del Ktr, Kte 
            else:
                y_pred = ridge_fit(X_train_s[sub_idx], y_train[sub_idx], X_test_s, λ, center=center, y_mean=y_global_mean, kernel=kern)
################################################################
            target = y_true_test if w_true is not None else y_test
            ls.append(mean_squared_error(target, y_pred))
        losses.append(np.mean(ls))
        stds.append(np.std(ls))
        print(f'  {n:6d}  |  {losses[-1]:.6e}  +/- {stds[-1]:.6e}')
    return np.array(losses), np.array(stds)




def fit_floor(P, losses, fit_min, fit_max, p0=None, fix_L_inf=None, err=None):
    """Fit losses(P) = A * P**-alpha + L_inf via nonlinear least squares, using only P in [fit_min, fit_max].
    If fix_L_inf is given, L_inf is held fixed at that value (only A, alpha are fit).
    If err is given (same length as P), points are weighted by inverse variance (absolute_sigma=True).
    Returns (A, alpha, L_inf)."""
    P = np.asarray(P, dtype=float)
    losses = np.asarray(losses, dtype=float)
    mask = (P >= fit_min) & (P <= fit_max)
    P_fit, losses_fit = P[mask], losses[mask]
    err_fit = np.asarray(err, dtype=float)[mask] if err is not None else None

    if fix_L_inf is not None:
        model = lambda P, A, alpha: A * P**(-alpha) + fix_L_inf
        if p0 is None:
            p0 = [max(losses_fit[0] - fix_L_inf, 1e-12), 1.0]
        (A, alpha), _ = curve_fit(model, P_fit, losses_fit, p0=p0, sigma=err_fit, absolute_sigma=err_fit is not None)
        return A, alpha, fix_L_inf

    def model(P, A, alpha, L_inf):
        return A * P**(-alpha) + L_inf

    if p0 is None:
        p0 = [max(losses_fit[0] - losses_fit[-1], 1e-12), 1.0, max(losses_fit[-1], 1e-12)]

    (A, alpha, L_inf), _ = curve_fit(model, P_fit, losses_fit, p0=p0, bounds=([0, 0, 0], [np.inf, np.inf, np.inf]),
                                      sigma=err_fit, absolute_sigma=err_fit is not None)
    return A, alpha, L_inf





def preprocess(Z): # drops constants, centers * /std
    Z = Z[:, Z.std(0) > 0]                      # drop constant columns (d=0 EFP, β=2 constants, all-zero Q entries)
    Z = (Z - Z.mean(0)) / Z.std(0)              # standardize each column
    Z  = Z / np.linalg.norm(Z, axis=1, keepdims=True)   # unit-normalize each event (to put on sphere, so NTK results hold ... )
    return Z



#########################
#### ===== NTK ===== #### 
#########################

# def ntk(x, xp):
#     nx, nxp = x.norm(dim=1, keepdim=True), xp.norm(dim=1, keepdim=True)
#     u = (x @ xp.T / (nx * nxp.T)).clamp(-1, 1)
#     # u = x @ xp.T / (nx * nxp.T)
#     th = torch.arccos(u)
#     return (nx * nxp.T) * (torch.sin(th) + 2*(torch.pi - th)*u) / (2*torch.pi)

def ntk(x, xp, depth=1):
    """NTK of a bias-free ReLU MLP with `depth` hidden layers (He init). depth=1 is the old 2-layer kernel (x2)."""
    nx, nxp = x.norm(dim=1, keepdim=True), xp.norm(dim=1, keepdim=True).T
    # norm = nx * nxp.T
    S = x @ xp.T                                                     # Sigma^(0): input Gram
    Th = S.clone()                                                   # Theta^(0)
    w = torch.empty_like(S)
    for _ in range(depth):
        S.div_(torch.mul(nx, nxp, out=w)).clamp_(-1, 1)              # u = cos(theta), written over S
        torch.arccos(S, out=w).neg_().add_(torch.pi)                 # w = pi - theta
        # u = (S / norm).clamp(-1, 1);  th = torch.arccos(u)           ## wastes memory to create u .... 
        # Sdot = (torch.pi - th) / torch.pi                            ## also wastes memory
        # S = norm * (torch.sin(th) + (torch.pi - th) * u) / torch.pi  ## also wastes memory
        # Th = Th * Sdot + S                                           ## also wastes memory
        Th.mul_(w).div_(torch.pi)                                    # Theta^(l-1) * Sdot,  Sdot = (pi - theta)/pi   (E[σ'σ'], He-normalised)
        S.mul_(w).add_(w.sin_())                                     # (pi - theta) u + sin(theta),  using sin(pi - theta) = sin(theta)
        S.mul_(torch.mul(nx, nxp, out=w)).div_(torch.pi)             # Sigma^(l) = norm * (...) / pi   (E[σσ]): next-layer Gram
        Th.add_(S)                                                   # Theta^(l) = Theta^(l-1) Sdot^(l) + Sigma^(l)
    return Th


#############################
#### ===== Laplace ===== #### 
#############################

def laplace(x, xp, ell=1.0):   # K(x, x') = exp(-|x - x'| / ell)
    return torch.exp(-torch.cdist(x, xp) / ell)



##################################################
#### ===== Compute Kernel Eigenspectrum ===== #### 
##################################################

def kernel_spectrum(X, kernel=None, depth=1, M=5000, seed=0):
    """Empirical Mercer spectrum under the distribution of rows of X."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), min(M, len(X)), replace=False)
    Xs = torch.as_tensor(np.asarray(X)[idx], dtype=torch.float64)
    K = ntk(Xs, Xs, depth) if kernel == "NTK" else laplace(Xs, Xs) if kernel == "Laplace" else Xs @ Xs.T
    # return np.clip(np.linalg.eigvalsh((K / len(idx)).numpy())[::-1], 1e-300, None)
    return np.linalg.eigvalsh((K / len(idx)).numpy())[::-1]

def kernel_spectrum_gpu(X, kernel=None, depth=1, M=None, seed=0, chunk=5000, dev=None): 
    dev = dev or ('cuda' if torch.cuda.is_available() else 'cpu')
    rng = np.random.default_rng(seed)
    if M is not None: X = np.asarray(X)[rng.choice(len(X), min(M, len(X)), replace=False)]
    X = torch.as_tensor(np.asarray(X), dtype=torch.float64, device=dev)
    N = len(X) 
    K = torch.empty((N,N), dtype=torch.float64, device=dev)
    for i in range(0, N, chunk): 
        if kernel == "NTK": K[i:i+chunk] = ntk(X[i:i+chunk], X, depth) 
        if kernel == "Laplace": K[i:i+chunk] = laplace(X[i:i+chunk], X) 
    # ev = torch.linalg.eigvalsh(K / N).flip(0).cpu().numpy(); 
    K /= N
    ev = torch.linalg.eigvalsh(K).flip(0).cpu().numpy()
    del K, X; torch.cuda.empty_cache()
    return ev


def kernel_spectrum_lanczos(X, kernel=None, depth=1, k=2000, chunk=5000, dev=None, dtype=torch.float64):   # top-k eigenvalues using all N rows, never forms NxN
    dev = dev or ('cuda' if torch.cuda.is_available() else 'cpu')
    X = torch.as_tensor(np.asarray(X), dtype=dtype, device=dev)
    K = (lambda a, b: ntk(a, b, depth)) if kernel == "NTK" else laplace if kernel == "Laplace" else None
    def Kv(v):
        v = torch.as_tensor(np.asarray(v, dtype=np.float64), dtype=dtype, device=dev).ravel()
        out = torch.empty(len(X), dtype=dtype, device=dev)
        for i in range(0, len(X), chunk): out[i:i+chunk] = K(X[i:i+chunk], X) @ v
        return (out / len(X)).double().cpu().numpy()
    return eigsh(LinearOperator((len(X), len(X)), matvec=Kv, dtype=np.float64), k=k, which='LA', return_eigenvectors=False)[::-1]


## Takes \lambda_i --> Gives you slope \alpha 
def alpha_eig(ev, lo=20, hi=400):
    k = np.arange(1, len(ev)+1)
    return -np.polyfit(np.log(k[lo:hi]), np.log(ev[lo:hi]), 1)[0]

## Takes \lambda_i --> Gives you slope \alpha (uses cumulative sum method, more accurate )
def alpha(ev, lo=50, hi=1000):
    tail = np.cumsum(ev[::-1])[::-1]; k = np.arange(1, len(tail)+1)
    return 1 - np.polyfit(np.log(k[lo:hi]), np.log(tail[lo:hi]), 1)[0]


def local_slope(lam, k=None, kmax=1000, w=1):
    """alpha(k) = -dlog(lam)/dlog(k) from a linear fit over |log k' - log k| <= w."""
    k = np.arange(1, len(lam) + 1) if k is None else np.asarray(k); m = (lam > 0) & (k <= kmax)
    lk, ll = np.log(k[m]), np.log(lam[m])
    a = [-np.polyfit(lk[np.abs(lk - x) <= w], ll[np.abs(lk - x) <= w], 1)[0] if (np.abs(lk - x) <= w).sum() > 2 else np.nan for x in lk]
    return k[m], np.array(a)









########### Cengiz Eq 25, ****  written from Claude and not verified ***** #############
def solve_kappa(eigs, P, λ):
    """Renormalized ridge κ from Eq. 23 of arXiv:2405.00592:  κ(1 - (1/P) Σ η/(η+κ)) = λ."""
    eigs = np.asarray(eigs, dtype=float)
    f = lambda kap: kap * (1.0 - np.sum(eigs / (eigs + kap)) / P) - λ
    hi = max(10 * eigs.max(), 10 * λ, 1.0)
    while f(hi) < 0:
        hi *= 10.0
    return brentq(f, 1e-300, hi, rtol=1e-15, maxiter=500)


def eg_theory(eigs, target_power, P, λ, sigma2=0.0):
    """Generalization error, Eq. 25 of arXiv:2405.00592 (Atanasov, Zavatone-Veth, Pehlevan):

        E_g = κ²/(1-γ) Σ_k  v_k² / (κ + η_k)²  +  σ² γ/(1-γ)

    eigs         : η_k, covariance eigenvalues (linear) or Mercer eigenvalues (kernel).
    target_power : v_k² = η_k * w_k², the target's power in eigenmode k.
    λ            : ridge, in the same convention as ridge_fit (A = K + λ P I).

    Takes the full spectrum, so it needs no power-law assumption. Returns (E_g, κ, γ)."""
    eigs = np.asarray(eigs, dtype=float)
    v2 = np.asarray(target_power, dtype=float)
    kap = solve_kappa(eigs, P, λ)
    gam = np.sum(eigs**2 / (eigs + kap)**2) / P
    Eg = kap**2 / (1 - gam) * np.sum(v2 / (eigs + kap)**2) + sigma2 * gam / (1 - gam)
    return Eg, kap, gam


def spectrum_and_target(X, y, kernel=None):
    """Mercer eigenvalues and per-mode target power (η_k, v_k²) for use with eg_theory.
    For kernel != None the target must be projected onto the gram eigenvectors, so this
    needs eigenvectors and is therefore more expensive than eigenvalues alone."""
    Xs = torch.as_tensor(np.asarray(X), dtype=torch.float64)
    K = ntk(Xs, Xs) if kernel == "NTK" else Xs @ Xs.T
    M = len(Xs)
    ev, U = np.linalg.eigh((K / M).numpy())
    ev, U = ev[::-1], U[:, ::-1]
    return np.clip(ev, 0.0, None), (U.T @ np.asarray(y, dtype=float))**2 / M

