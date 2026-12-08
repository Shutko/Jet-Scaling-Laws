from pathlib import Path

import numpy as np

from NTK_spectrum import SAMPLES, trusted_k

PER_DECADE, J_MIN, WINDOW = 1000, 3, np.sqrt(2)


def load_spectra(spec_dir, N, depth=4):
    """lambda_k(N) of the SAMPLES samples of size N saved in spec_dir: shape (SAMPLES, N), row s = sample s."""
    return np.stack([np.load(Path(spec_dir) / f"L{depth}_N{N}_s{s}.npy") for s in range(SAMPLES)])


def spectrum_mean(spec_dir, N, depth=4, relative=False):
    """Mean over the samples of lambda_k(N), and its SEM: two arrays of shape (N,).

    SEM = (standard deviation over the samples, with 1/(S - 1)) / sqrt(S), S = SAMPLES.
    relative=True: each sample's lambda_k divided by its own lambda_1 first, so the SEM of
    lambda_k / lambda_1 includes lambda_1's scatter.
    """
    lam = load_spectra(spec_dir, N, depth)
    if relative:
        lam = lam / lam[:, :1]
    return lam.mean(axis=0), lam.std(axis=0, ddof=1) / np.sqrt(len(lam))


def richardson_samples(spec_dir, N, depth=4):
    """lambda^inf_{s,k} = 2 lambda_{s,k}(N) - lambda_{s,k}(N/2) of each sample: shape (SAMPLES, N/2)."""
    lam = load_spectra(spec_dir, N, depth)[:, : N // 2]
    return 2 * lam - load_spectra(spec_dir, N // 2, depth)


def richardson_mean(spec_dir, N, depth=4, relative=False):
    """Mean over the samples of lambda^inf_{s,k} = 2 lambda_{s,k}(N) - lambda_{s,k}(N/2), and its
    SEM: two arrays of shape (N/2,), k = 1, ..., N/2.

    lambda_{s,k}(N/2) is sample s's half. If lambda_k(N) = lambda_k + c_k / N + O(1/N^2), then
    lambda^inf = lambda_k + O(1/N^2): the 1/N term cancels. SEM and relative as in spectrum_mean.
    """
    lam_inf = richardson_samples(spec_dir, N, depth)
    if relative:
        lam_inf = lam_inf / lam_inf[:, :1]
    return lam_inf.mean(axis=0), lam_inf.std(axis=0, ddof=1) / np.sqrt(len(lam_inf))


def fit_alpha(lam, k_min=50, k_max=1000):
    """(alpha, ln A) of lambda_k = A k^(-alpha) on k_min <= k <= k_max: the least-squares line
    through the points (ln k, ln lambda_k), one point per k. lam[0] is lambda_1."""
    k = np.arange(k_min, k_max + 1)
    slope, intercept = np.polyfit(np.log(k), np.log(lam[k_min - 1 : k_max]), 1)
    return -slope, intercept


def centres(J, per_decade=PER_DECADE, j_min=J_MIN, window=WINDOW):
    """Window centres k from j_min to J / window (real numbers), geometric, per_decade per decade."""
    I = int(np.log10(J / window / j_min) * per_decade) + 1
    return np.geomspace(j_min, J / window, I)


def window(k):
    """The indices k' with k / WINDOW <= k' <= k * WINDOW (the 1e-9 keeps an integer end inside)."""
    return np.arange(int(np.ceil(k / WINDOW - 1e-9)), int(np.floor(k * WINDOW + 1e-9)) + 1)


def local_exponent(lam, k):
    """a(k): alpha of lam over k's window, k/sqrt2 <= k' <= sqrt2 k (fit_alpha on window(k))."""
    w = window(k)
    return fit_alpha(lam, w[0], w[-1])[0]


def sample_exponents(samples, ks):
    """a(k) of each sample (rows of samples) at the centres ks: shape (samples, len(ks))."""
    return np.array([[local_exponent(x, k) for k in ks] for x in samples])


def local_exponents(samples, ks):
    """a(k) of the mean of the samples (rows of samples), and the SEM of the per-sample a(k):
    two arrays, one value per centre in ks."""
    mean = samples.mean(axis=0)
    a = np.array([local_exponent(mean, k) for k in ks])
    a_s = sample_exponents(samples, ks)
    return a, a_s.std(axis=0, ddof=1) / np.sqrt(len(samples))


def tail_sum(p):
    """T(k) = sum_{j >= k} p_j for k = 1, ..., len(p): shape (len(p),); p[0] is p_1.

    Summed from the last mode up, smallest terms first, so the small tail is not lost in rounding.
    """
    return np.cumsum(p[::-1])[::-1]


def fit_r(lam, T, k_min=50, k_max=1000):
    """(r, ln B) of sqrt(T(k)) = B lambda_k^r on k_min <= k <= k_max: the least-squares line through
    the points (ln lambda_k, ln sqrt(T(k))), one point per k. lam[0] is lambda_1, T[0] is T(1)."""
    k = slice(k_min - 1, k_max)
    return tuple(np.polyfit(np.log(lam[k]), 0.5 * np.log(T[k]), 1))


def local_r(lam, T, k):
    """r(k): r of fit_r over k's window, k/sqrt2 <= k' <= sqrt2 k."""
    w = window(k)
    return fit_r(lam, T, w[0], w[-1])[0]


def tail_samples(spec_dir, N, depth=4):
    """T_{s,k}(N) = tail_sum of sample s's lambda_k(N) (the random target, p_k = lambda_k): shape (SAMPLES, N)."""
    return np.array([tail_sum(x) for x in load_spectra(spec_dir, N, depth)])


def richardson_tails(spec_dir, N, depth=4):
    """T^inf_{s,k} = 2 T_{s,k}(N) - T_{s,k}(N/2) of each sample: shape (SAMPLES, N/2)."""
    return 2 * tail_samples(spec_dir, N, depth)[:, : N // 2] - tail_samples(spec_dir, N // 2, depth)


def local_rs(lam_samples, T_samples, ks):
    """r(k) of the mean of the samples (rows of lam_samples and T_samples), and the SEM of the
    per-sample r(k): two arrays, one value per centre in ks."""
    lam, T = lam_samples.mean(axis=0), T_samples.mean(axis=0)
    r = np.array([local_r(lam, T, k) for k in ks])
    r_s = np.array([[local_r(l, t, k) for k in ks] for l, t in zip(lam_samples, T_samples)])
    return r, r_s.std(axis=0, ddof=1) / np.sqrt(len(r_s))


def load_tails(tail_dir, N, depth=4):
    """T_{s,k} of a target that save_tails saved in tail_dir, for the samples of size N (or the
    halves, N = half size): shape (SAMPLES, K), k = 1, ..., K; K = the samples' cutoff N/30."""
    return np.stack([np.load(Path(tail_dir) / f"L{depth}_N{N}_s{s}.npy") for s in range(SAMPLES)])


def richardson_saved_tails(tail_dir, N, depth=4):
    """T^inf_{s,k} = 2 T_{s,k}(N) - T_{s,k}(N/2) of each sample, from the saved tails: shape (SAMPLES, N/30)."""
    return 2 * load_tails(tail_dir, N, depth) - load_tails(tail_dir, N // 2, depth)
