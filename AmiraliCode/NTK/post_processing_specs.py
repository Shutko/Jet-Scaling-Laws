from pathlib import Path

import numpy as np

from NTK_spectrum import SAMPLES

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


def u_bar(lam_cal, lam_ref):
    """The centres k and u_bar(k), the mean of u_k' = lam_cal_k' / lam_ref_k' - 1 over k's window.

    lam_cal: the mean Richardson spectrum of N_cal events (N_cal/2 values); lam_ref: that of
    N_ref >> N_cal events, standing in for the true spectrum.
    """
    J = len(lam_cal)
    u = lam_cal / lam_ref[:J] - 1
    ks = centres(J)
    return ks, np.array([u[window(k) - 1].mean() for k in ks])


def trust_fraction(lam_cal, lam_ref):
    """x* = k*(N_cal) / (N_cal/2): a Richardson spectrum of N events is trusted for k <= k*(N) = x* N/2.

    k*(N_cal) is the centre right after u_bar's last change of sign from negative to non-negative
    (the "spike"); lam_cal, lam_ref as in u_bar. Assumes the bias depends on k/N only.
    """
    ks, ub = u_bar(lam_cal, lam_ref)
    up = np.flatnonzero((ub[:-1] < 0) & (ub[1:] >= 0))
    return ks[up[-1] + 1] / len(lam_cal) if len(up) else np.nan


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


def bias_curve(cal, ref):
    """The bias of a(k) at N_cal against N_ref, as a function of x = k / (N_cal/2): x, delta_bar, se.

    cal, ref: Richardson samples (rows) of N_cal and of N_ref >> N_cal events, ref standing in for the truth.
    delta_{s s'}(k) = a(k) of cal sample s - a(k) of ref sample s', at the centres k of N_cal/2, then averaged
    over the centres k' with k / WINDOW <= k' <= k * WINDOW (only k with that whole range).
    delta_bar: the mean over the pairs (s, s'); se: its standard error, the SEMs over s and over s' in quadrature.
    """
    J = cal.shape[1]
    ks = centres(J)
    d = sample_exponents(cal, ks)[:, None, :] - sample_exponents(ref, ks)[None, :, :]
    inner = (ks >= ks[0] * WINDOW) & (ks <= ks[-1] / WINDOW)
    d = np.stack([d[:, :, (ks >= k / WINDOW) & (ks <= k * WINDOW)].mean(axis=-1) for k in ks[inner]], axis=-1)
    se = np.sqrt(d.mean(axis=1).var(axis=0, ddof=1) / len(cal) + d.mean(axis=0).var(axis=0, ddof=1) / len(ref))
    return ks[inner] / J, d.mean(axis=(0, 1)), se


def bias_bound(x_b, delta_bar, se, x):
    """B(x) = min over x' >= x of |delta_bar(x')| + se(x'), interpolated in ln x at x.

    x_b, delta_bar, se: from bias_curve. Below x_b's range B is its smallest value (the min over all x');
    above it, NaN. The min assumes the bias does not grow as x shrinks.
    """
    B = np.minimum.accumulate((np.abs(delta_bar) + se)[::-1])[::-1]
    return np.interp(np.log(x), np.log(x_b), B, left=B[0], right=np.nan)


def local_exponents_unc(samples, cal, ks):
    """a(k) of the mean of the samples at the centres ks, its uncertainty sqrt(SEM^2 + B^2), the SEM and B.

    samples: Richardson samples (rows) of N events; cal: those of N_cal < N events, whose bias against
    samples gives B at x = k / (N/2) (bias_curve, bias_bound). Assumes the bias depends on k/N only.
    """
    a, sem = local_exponents(samples, ks)
    B = bias_bound(*bias_curve(cal, samples), ks / samples.shape[1])
    return a, np.hypot(sem, B), sem, B
