"""Reading the saved spectra, tails and KRR draws of a key, and the quantities the plots show.

Spectra: lambda_{s,k}(N), all N eigenvalues of sample s of size N (spectrum.py), one row per sample; their mean over
the samples with its SEM; the Richardson extrapolation lambda^inf_k = 2 lambda_k(N) - lambda_k(N/2), k <= N/2, from
a sample and its half, which cancels the 1/N term of the mean's N-dependence. A spectrum is trusted for
k <= N/30 (spectrum.trusted_k): the local exponents stay inside it, and the default fit window (50, 1000) does at N = 1e5.
Local exponents: a(k), the local alpha, is minus
the slope of the least-squares line through (ln k', ln lambda_k') over the window k / sqrt(2) <= k' <= sqrt(2) k; r(k) is the slope of
ln sqrt(T(k')) against ln lambda_k' over the same window (the r plots). SEMs over the samples use 1/(S - 1).

KRR: the loss L(P') at each checkpoint P', pooled over the sets of draws that reach P' (a set with p_max gives the
loss at every P' <= p_max), and its uncertainty, the SEM over the draws.
"""

import numpy as np

from keys import KRR_DRAWS, KRR_N_TEST, NTK_SAMPLES, paths

# The local exponents' windows: centres per decade, the first centre, the half-width factor (k / factor <= k' <= k * factor)
CENTRES_PER_DECADE, FIRST_CENTRE, WINDOW_FACTOR = 1000, 3, np.sqrt(2)


# Spectra


def load_spectra(key, N):
    """lambda_{s,k}(N) of the NTK_SAMPLES samples with N events: an array (NTK_SAMPLES, N), row s sample s.

    Inputs:
    N: the sample size (one of NTK_SIZES), or a half's size: the files are named by their own n (pipeline.sample_name).
    """
    return np.stack([np.load(paths(key)["spectra"] / f"L{key['depth']}_N{N}_s{s}.npy") for s in range(NTK_SAMPLES)])


def spectrum_mean(key, N, relative=False):
    """The mean over the samples of lambda_k(N) and its SEM: two arrays (N,).

    Inputs:
    relative: True divides each sample's lambda_k by its own lambda_1 first (the SEM then includes lambda_1's scatter).
    """
    lam = load_spectra(key, N)
    if relative:
        lam = lam / lam[:, :1]
    return lam.mean(axis=0), lam.std(axis=0, ddof=1) / np.sqrt(len(lam))


def richardson_samples(key, N):
    """lambda^inf_{s,k} = 2 lambda_{s,k}(N) - lambda_{s,k}(N/2) of each sample, from the sample and its half, for
    k <= N/2: (NTK_SAMPLES, N/2).

    Inputs:
    N: the sample size, not the half's.
    """
    return 2 * load_spectra(key, N)[:, : N // 2] - load_spectra(key, N // 2)


def richardson_mean(key, N, relative=False):
    """The mean over the samples of lambda^inf_{s,k} (richardson_samples) and its SEM: two arrays (N/2,); relative as
    in spectrum_mean."""
    lam_inf = richardson_samples(key, N)
    if relative:
        lam_inf = lam_inf / lam_inf[:, :1]
    return lam_inf.mean(axis=0), lam_inf.std(axis=0, ddof=1) / np.sqrt(len(lam_inf))


# Fits and their two uncertainties

# Three exponents: alpha of lambda_k = A k^(-alpha), r of sqrt(T(k)) = B lambda_k^r, gamma of L(P') = C P'^(-gamma).
# Each has two functions:
#   fit_<exponent>: the plain least-squares line through one curve's points in log-log, returning (exponent, intercept);
#       given several curves as rows, one fit per row. This is what the figures draw as the fit line.
#   <exponent>_with_uncertainties: the exponent of the mean curve with its two uncertainties, the triple
#       (value, u_samples, u_fit):
#       value:      fit_<exponent> on the mean curve;
#       u_samples:  fit_<exponent> on each sample's own curve (each spectrum, each tail, each KRR draw), then the SEM
#                   of those exponents, SD / sqrt(number of samples);
#       u_fit:      the standard error of the slope of the weighted least-squares line through the mean curve, with
#                   weights 1 / SEM^2 from the mean's SEM at each point (weighted_line_fit), which treats the points as
#                   independent.
# The tables call u_samples "over the samples" and u_fit "of the fit".
# For gamma, the samples are the draws whose curve covers the whole fit window: all the draws when the window ends at
# or below the smaller set's p_max, the longer draws alone when it goes beyond.
# The local exponents (next block) are the same triples over the window k / sqrt(2) <= k' <= sqrt(2) k around each
# centre k (or P').


def fit_alpha(lam, k_min=50, k_max=1000):
    """(alpha, ln A) of lambda_k = A k^(-alpha): the least-squares line through the points (ln k, ln lambda_k),
    k_min <= k <= k_max.

    Inputs:
    lam: a spectrum, lam[0] = lambda_1 (load_spectra's row, or a mean over rows); or several spectra as rows.
    k_min, k_max: the fit window in ranks k.

    Output: alpha and ln A, scalars; arrays (rows,) when lam holds several spectra, one fit per row.
    """
    k = np.arange(k_min, k_max + 1)
    slope, intercept = np.polyfit(np.log(k), np.log(lam[..., k_min - 1 : k_max]).T, 1)
    return -slope, intercept


def fit_r(lam, T, k_min=50, k_max=1000):
    """(r, ln B) of sqrt(T(k)) = B lambda_k^r: the least-squares line through the points (ln lambda_k, ln sqrt(T(k))),
    k_min <= k <= k_max.

    Inputs:
    lam: a spectrum, lam[0] = lambda_1; or several spectra as rows.
    T: the tail of the same sample, T[0] = T(1) (load_tails); or several tails as rows, row s against row s of lam.
    k_min, k_max: the fit window in ranks k.

    Output: r and ln B, scalars; arrays (rows,) when lam and T hold several samples, one fit per row.
    """
    w = slice(k_min - 1, k_max)
    if lam.ndim == 1:
        return tuple(np.polyfit(np.log(lam[w]), 0.5 * np.log(T[w]), 1))
    return tuple(np.array([fit_r(l, t, k_min, k_max) for l, t in zip(lam, T)]).T)


def fit_gamma(P, L, p_range=(50, 1000)):
    """(gamma, ln C) of L(P') = C P'^(-gamma): the least-squares line through the points (ln P', ln L(P')) at the
    checkpoints P' in the window.

    Inputs:
    P: the checkpoints P' (krr_table's P_array).
    L: the loss at each checkpoint, e.g. the mean over the draws (KRR_final_loss_fn); or several curves as rows.
    p_range: the fit window (P_min, P_max) in training sizes P'.

    Output: gamma and ln C, scalars; arrays (rows,) when L holds several curves, one fit per row.
    """
    m = (P >= p_range[0]) & (P <= p_range[1])
    slope, intercept = np.polyfit(np.log(P[m]), np.log(L[..., m]).T, 1)
    return -slope, intercept


def weighted_line_fit(x, y, sigma):
    """(slope, intercept, slope's standard error) of the least-squares line through the points (x, y) with weights
    1 / sigma^2.

    Inputs:
    x, y: the points, arrays of one length.
    sigma: the uncertainty of each y, the same length.

    Output: the slope, the intercept and the standard error of the slope, from the sigmas alone (the covariance is not
    rescaled by the residuals), as if the points were independent with error bars sigma.
    """
    (slope, intercept), cov = np.polyfit(x, y, 1, w=1 / sigma, cov="unscaled")
    return slope, intercept, np.sqrt(cov[0, 0])


def sem_over_rows(samples):
    """The SEM of each column of samples over its rows: SD (1/(S - 1)) over sqrt(S), with S the rows that are not NaN
    in that column.

    Inputs:
    samples: (rows, columns), one sample per row; NaN entries are left out.

    Output: an array (columns,).
    """
    S = (~np.isnan(samples)).sum(axis=0)
    return np.nanstd(samples, axis=0, ddof=1) / np.sqrt(S)


def alpha_with_uncertainties(samples, k_min=50, k_max=1000):
    """alpha of the mean spectrum on k_min <= k <= k_max with its two uncertainties: (alpha, u_samples, u_fit).

    Inputs:
    samples: the spectra, one per row (load_spectra or richardson_samples).
    k_min, k_max: the fit window in ranks k.

    Output: alpha of fit_alpha on the mean of the rows; u_samples, the SEM of fit_alpha's alpha over the rows; u_fit,
    the slope error of weighted_line_fit through the mean with the SEM of ln lambda_k as error bars.
    """
    mean, err = samples.mean(axis=0), sem_over_rows(samples)
    k, w = np.arange(k_min, k_max + 1), slice(k_min - 1, k_max)
    alpha_per_sample = fit_alpha(samples, k_min, k_max)[0]
    u_samples = alpha_per_sample.std(ddof=1) / np.sqrt(len(samples))
    u_fit = weighted_line_fit(np.log(k), np.log(mean[w]), err[w] / mean[w])[2]  # d ln lambda = d lambda / lambda
    return fit_alpha(mean, k_min, k_max)[0], u_samples, u_fit


def r_with_uncertainties(lam_samples, T_samples, k_min=50, k_max=1000):
    """r of the mean spectrum and the mean tail on k_min <= k <= k_max with its two uncertainties: (r, u_samples, u_fit).

    Inputs:
    lam_samples: the spectra, one per row (load_spectra or richardson_samples).
    T_samples: the tails of the same samples, one per row (load_tails or richardson_tails).
    k_min, k_max: the fit window in ranks k.

    Output: r of fit_r on the means of the rows; u_samples, the SEM of fit_r's r over the rows; u_fit, the slope error
    of weighted_line_fit through the means with the SEM of ln sqrt(T(k)) as error bars, lambda_k taken exact.
    """
    lam, T, T_err = lam_samples.mean(axis=0), T_samples.mean(axis=0), sem_over_rows(T_samples)
    w = slice(k_min - 1, k_max)
    r_per_sample = fit_r(lam_samples, T_samples, k_min, k_max)[0]
    u_samples = r_per_sample.std(ddof=1) / np.sqrt(len(lam_samples))
    u_fit = weighted_line_fit(np.log(lam[w]), 0.5 * np.log(T[w]), 0.5 * T_err[w] / T[w])[2]  # d ln sqrt(T) = dT / 2T
    return fit_r(lam, T, k_min, k_max)[0], u_samples, u_fit


def gamma_with_uncertainties(P, table, p_range=(50, 1000)):
    """gamma of the mean loss on the window p_range with its two uncertainties: (gamma, u_samples, u_fit).

    Inputs:
    P, table: the checkpoints and the draws' losses, one draw per row, NaN beyond the draw's p_max (krr_table).
    p_range: the fit window (P_min, P_max) in training sizes P'.

    Output: gamma of fit_gamma on the mean, over the covering draws (those whose row has no NaN in the window), of the
    loss at each checkpoint; u_samples, the SEM of fit_gamma's gamma over the covering draws; u_fit, the slope error of
    weighted_line_fit through that mean with the SEM of ln L(P') over the covering draws as error bars. So the value and
    both uncertainties come from the same draws: all of them below the shortest set's p_max, the longer sets above.
    """
    m = (P >= p_range[0]) & (P <= p_range[1])
    covering = table[~np.isnan(table[:, m]).any(axis=1)]  # the draws whose curve reaches the window's end
    L, L_err = np.nanmean(covering, axis=0), sem_over_rows(covering)
    gamma_per_draw = fit_gamma(P, covering, p_range)[0]
    u_samples = gamma_per_draw.std(ddof=1) / np.sqrt(len(covering))
    u_fit = weighted_line_fit(np.log(P[m]), np.log(L[m]), L_err[m] / L[m])[2]  # d ln L = dL / L
    return fit_gamma(P, L, p_range)[0], u_samples, u_fit


# Local exponents

# a(k), r(k) and gamma(P'): the triples (value, u_samples, u_fit) above, fitted on the window
# k / WINDOW_FACTOR <= k' <= k * WINDOW_FACTOR around each centre k (or P'). The centres are real numbers, geometric,
# CENTRES_PER_DECADE per decade from FIRST_CENTRE; the window's ranks are the integers inside it.


def window_centres(k_max, per_decade=CENTRES_PER_DECADE, first=FIRST_CENTRE, factor=WINDOW_FACTOR):
    """The centres k of the local-exponent windows, from first up to k_max / factor, so that every window stays
    within k' <= k_max.

    Inputs:
    k_max: the last rank the windows may use (trusted_k(N) for a spectrum of N events).
    per_decade, first, factor: the centres per decade, the first centre, the window's half-width factor.

    Output: an array of real numbers, geometric, per_decade per decade.
    """
    I = int(np.log10(k_max / factor / first) * per_decade) + 1
    return np.geomspace(first, k_max / factor, I)


def window_ranks(k):
    """The integer ranks k' in the window of centre k, k / WINDOW_FACTOR <= k' <= k * WINDOW_FACTOR: an array of ints.
    The 1e-9 keeps an end that is an integer up to rounding inside the window."""
    return np.arange(int(np.ceil(k / WINDOW_FACTOR - 1e-9)), int(np.floor(k * WINDOW_FACTOR + 1e-9)) + 1)


def local_alpha(samples, ks):
    """a(k) at the centres ks: alpha_with_uncertainties over each centre's window.

    Inputs:
    samples: the spectra, one per row (load_spectra or richardson_samples).
    ks: the centres (window_centres).

    Output: three arrays (len(ks),): a(k), u_samples, u_fit.
    """
    return np.array([alpha_with_uncertainties(samples, window_ranks(k)[0], window_ranks(k)[-1]) for k in ks]).T


def local_r(lam_samples, T_samples, ks):
    """r(k) at the centres ks: r_with_uncertainties over each centre's window.

    Inputs:
    lam_samples, T_samples: the spectra and the tails of the same samples, one per row.
    ks: the centres (window_centres).

    Output: three arrays (len(ks),): r(k), u_samples, u_fit.
    """
    return np.array([r_with_uncertainties(lam_samples, T_samples, window_ranks(k)[0], window_ranks(k)[-1])
                     for k in ks]).T


def local_gamma(P, table, centres_P, min_points=5):
    """gamma(P') at the centres centres_P: gamma_with_uncertainties over the window
    P' / WINDOW_FACTOR <= P'' <= P' * WINDOW_FACTOR.

    Inputs:
    P, table: the checkpoints and the draws' losses (krr_table).
    centres_P: the centres P', real numbers.
    min_points: a window with fewer checkpoints than this gives NaN (the checkpoint grid is coarse below P' = 10).

    Output: three arrays (len(centres_P),): gamma(P'), u_samples, u_fit.
    """
    out = []
    for c in centres_P:
        p_range = (c / WINDOW_FACTOR, c * WINDOW_FACTOR)
        enough = ((P >= p_range[0]) & (P <= p_range[1])).sum() >= min_points
        out.append(gamma_with_uncertainties(P, table, p_range) if enough else (np.nan, np.nan, np.nan))
    return np.array(out).T


# Tails


def load_tails(key, N, target):
    """T_{s,k}, a target's tail T(k) = sum_{j >= k} p_j on each sample with N events (pipeline.save_spectra):
    (NTK_SAMPLES, N).

    Inputs:
    N: the sample size or a half's size (files named by their own n).
    target: the key's labelled target, or "K-random".
    """
    return np.stack([np.load(paths(key)["tails"] / target / f"L{key['depth']}_N{N}_s{s}.npy")
                     for s in range(NTK_SAMPLES)])


def richardson_tails(key, N, target):
    """T^inf_{s,k} = 2 T_{s,k}(N) - T_{s,k}(N/2) of each sample, from the saved tails of the sample and its half, for
    k <= N/2: (NTK_SAMPLES, N/2); N the sample size, not the half's."""
    return 2 * load_tails(key, N, target)[:, : N // 2] - load_tails(key, N // 2, target)


# KRR


def load_krr_draws(key):
    """The saved sets of KRR draws of the key (pipeline.save_krr_draws), one npz per entry of KRR_DRAWS, as a list of
    dicts: P_array, L_<target> (shape (n_draws, len(P_array))), seconds, p_max, n_test, n_draws, depth, sb2, normalize."""
    return [dict(np.load(paths(key)["krr"] / f"L{key['depth']}_P{p_max}_NT{KRR_N_TEST}_gpu.npz"))
            for p_max, _ in KRR_DRAWS]


def krr_table(key, target):
    """All the draws' losses in one table, pooling the sets of draws (load_krr_draws).

    Inputs:
    target: "thrust" (the key's labelled target) or "K-random".

    Output:
    P_array: the checkpoints P' of the set with the largest p_max.
    table: (all draws, len(P_array)), a row per draw and a column per P', blank (NaN) where the draw's set has its
        p_max below P'.

    Method: for p_max values that are powers of ten, a smaller p_max's checkpoints are the first ones of a larger
    p_max's (krr_gpu.checkpoints), so a set fills the first columns; checked here.
    Stops: if two sets share a p_max, differ in n_test or depth, have checkpoints that are not the first ones of the
    largest set's, or hold a loss that is not a number.
    """
    sets = sorted(load_krr_draws(key), key=lambda d: len(d["P_array"]))  # the set with the largest p_max last
    P_array = sets[-1]["P_array"]
    assert len({int(d["p_max"]) for d in sets}) == len(sets), "two sets with the same p_max"
    assert len({(int(d["n_test"]), int(d["depth"])) for d in sets}) == 1, "the sets differ in n_test or depth"
    rows = []
    for d in sets:
        L_set = d["L_" + target]  # shape (the set's draws, its checkpoints)
        m = L_set.shape[1]
        assert np.array_equal(d["P_array"], P_array[:m]), "a set's checkpoints are not the first ones of the largest"
        assert np.isfinite(L_set).all(), "a loss that is not a number"  # NaN marks only the padding below
        padded = np.full((len(L_set), len(P_array)), np.nan)  # NaN at the P' above this set's p_max
        padded[:, :m] = L_set
        rows.append(padded)
    return P_array, np.concatenate(rows)


def KRR_final_loss_fn(key, target):
    """The loss L(P') at each checkpoint P' and its SEM over the draws, pooling the sets of draws that reach P'.

    Inputs:
    target: "thrust" (the key's labelled target) or "K-random".

    Output:
    P_array: the checkpoints P' (krr_table).
    L: the mean of the draws' losses at each P'.
    SEM: L's standard error: the sample standard deviation of the draws' losses (1/(n - 1)) over sqrt(n).
    n: the number of draws at each P'.
    """
    P_array, table = krr_table(key, target)
    n = (~np.isnan(table)).sum(axis=0)  # the draws at each P': the column's entries that are not NaN
    # np.nanmean, np.nanstd: the mean and the standard deviation, leaving out NaN
    return P_array, np.nanmean(table, axis=0), np.nanstd(table, axis=0, ddof=1) / np.sqrt(n), n
