"""The three figures of one event type, from its saved files: the NTK spectrum, the r plot and the KRR learning curve.

Each figure shows the means over the samples (spectra, tails) or the draws (KRR) with their SEM bands, and the
power-law fit on the default window, with the fitted exponent and its uncertainty in the legend:
    spectrum:  lambda_k / lambda_1 against k, with alpha of lambda_k = A k^(-alpha) (post_processing.fit_alpha), and
               the local exponent a(k) under it;
    r plot:    sqrt(T(k)) against lambda_k for each target, with r of sqrt(T(k)) = B lambda_k^r (post_processing.fit_r),
               and the local exponent r(k) under it;
    KRR:       the test loss L(P') against the training size P' for each target, with gamma of L = C P'^(-gamma), and
               the local exponent gamma(P') under it.
Two estimates of the spectrum and the tails are drawn and fitted: lambda_k(N) at the largest sample size N (all N
modes), and the Richardson extrapolation 2 lambda_k(N) - lambda_k(N/2) (post_processing.richardson_samples, N/2
modes), the one nearer the N -> infinity spectrum; the fit line is drawn on the Richardson one. A spectrum is trusted
for k <= N/30 (the half's for k <= N/60); the local exponents stop at N/30 and the default fit window stays below N/60.

The fits are post_processing's fit_alpha, fit_r and fit_gamma, on the mean curve. Each exponent comes with two
uncertainties, (value, black, blue) throughout: black, the scatter of the fit over the samples (alpha and r: the SEM
of the per-sample fits; gamma: the standard deviation over bootstrap resamples of the draws); blue, the standard
error of the fit to the mean curve weighted by the curve's SEM error bars (post_processing.weighted_fit), which
treats the points as independent. The tables and the summary plot show both, blue in blue.

save_all(key) writes the three figures (pdf and png) and a table of the exponents into plots/NTK-r-KRR/<event
name>/<M, features, kernel, target, depth>/; the notebook notebooks/NTK-r-KRR.ipynb calls the plot_* functions for a list
of keys with windows of its choice.
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # AmiraliCode, so that this file imports its modules from anywhere

from keys import KRR_TARGETS, NTK_SAMPLES, NTK_SIZES, event_name, kernel_name  # noqa: E402
from post_processing import (KRR_final_loss_fn, centres, fit_alpha, fit_gamma, fit_r, krr_table, load_krr_draws,  # noqa: E402
                             load_spectra, load_tails, local_exponents, local_rs, richardson_samples, richardson_tails,
                             weighted_fit)
from spectrum import trusted_k  # noqa: E402

PLOTS = Path(__file__).resolve().parent / "NTK-r-KRR"  # where save_all writes
N_DEFAULT = NTK_SIZES[0]  # the sample size the figures show
K_FIT = (50, 1000)  # the fit window of alpha and r: ranks k_min <= k <= k_max
P_FIT = (50, 1000)  # the fit window of gamma: checkpoints P_min <= P' <= P_max
N_BOOT, BOOT_SEED = 200, 0  # bootstrap resamples of the KRR draws for gamma's uncertainty
MIN_POINTS = 5  # checkpoints a local-gamma window needs (the grid is coarse below P' = 10)
HIGHLIGHT_UNDECIDED = True  # paints the local-exponent labels a(k), r(k), gamma(P') yellow while it is undecided whether those rows stay
PROCESS = {"Zqq": r"$Z \to q\bar q$"}  # the process field of a key, in words
COLOURS = {"N": "C0", "richardson": "C1", "fit": "red"}  # the two estimates and the fit line
TARGET_COLOURS = {"thrust": "C0", "K-random": "C2"}  # the KRR curves


# Text


def pm(x, e):
    """'x ± e' with e to one significant digit and x to the same decimal place (e.g. 1.523 ± 0.012 -> '1.52 ± 0.01')."""
    d = -int(np.floor(np.log10(e)))  # the decimal place of e's first significant digit (negative left of the point)
    d = -int(np.floor(np.log10(round(e, d))))  # again, in case rounding carried e to the next power of ten
    return f"{round(x, d):.{max(d, 0)}f} ± {round(e, d):.{max(d, 0)}f}"


def setting(key, N=None):
    """The key in words for a title: process, energy, alpha_s, quark masses; then M, features and their normalization,
    depth, sigma_b^2 and, if given, N."""
    process = PROCESS.get(key["process"], key["process"])
    running = "running" if key["alpha_s_running"] else "fixed"
    masses = "massless" if key["massless"] else "massive"
    line1 = rf"{process}, $\sqrt{{s}} = {key['ecm']}$ GeV, $\alpha_s = {key['alpha_s']}$ {running}, {masses} quarks"
    norm = {"none": "standardized", "1": "normalized to 1", "sqrt_n0": r"normalized to $\sqrt{n_0}$"}[key["normalize"]]
    line2 = rf"$M = {key['M']}$, {key['features']} {norm}, NTK depth {key['depth']}, $\sigma_b^2 = {key['sb2']:g}$"
    if N is not None:
        line2 += rf", $N$ = {N:,} ({NTK_SAMPLES} samples)"
    return line1 + "\n" + line2


def _band(ax, x, y, err, colour, label, **kw):
    """A line with its SEM band, as one legend entry (the handle is the band and the line together)."""
    line, = ax.plot(x, y, color=colour, linewidth=1, **kw)
    band = ax.fill_between(x, y - err, y + err, color=colour, alpha=0.25, linewidth=0)
    return (band, line), label


def _style(ax, xlabel=None, ylabel=None, xlog=True, ylog=False):
    if xlog:
        ax.set_xscale("log")
    if ylog:
        ax.set_yscale("log")
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=12)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=12)
    ax.grid(True, which="both", alpha=0.3)


# Spectrum


def spectrum_estimates(key, N):
    """The two estimates of the spectrum at N: a dict of name -> array lambda_{s,k}, (samples, N) for name "N",
    lambda_k(N) (post_processing.load_spectra), and (samples, N/2) for "richardson", its Richardson extrapolation."""
    return {"N": load_spectra(key, N), "richardson": richardson_samples(key, N)}


def alpha_of(samples, k_range=K_FIT):
    """(alpha of the mean spectrum, black, blue) on the window k_range (post_processing.fit_alpha): black the SEM of
    the per-sample alphas, blue the weighted fit's error with the mean spectrum's SEM as error bars."""
    mean, sem = samples.mean(axis=0), samples.std(axis=0, ddof=1) / np.sqrt(len(samples))
    alpha, _ = fit_alpha(mean, *k_range)
    alpha_s = np.array([fit_alpha(x, *k_range)[0] for x in samples])
    w = slice(k_range[0] - 1, k_range[1])
    k = np.arange(k_range[0], k_range[1] + 1)
    blue = weighted_fit(np.log(k), np.log(mean[w]), sem[w] / mean[w])[2]  # d ln lambda = d lambda / lambda
    return alpha, alpha_s.std(ddof=1) / np.sqrt(len(samples)), blue


def plot_spectrum(key, N=N_DEFAULT, k_range=K_FIT, axes=None):
    """The spectrum figure: lambda_k / lambda_1 of both estimates with SEM bands and the fit line on the Richardson one;
    a(k) of both under it, with the reference line a = 1 + 1/d: the decay lambda_k ~ k^(-(1 + 1/d)) of the ReLU NTK's
    eigenvalues on inputs that fill a d-dimensional manifold, with d = 3M - 7 the dimension of the M-parton phase space
    (3M momentum components, minus 4 for the total energy and momentum, minus 3 rotations).

    Inputs:
    N: the sample size (one of NTK_SIZES).
    k_range: the fit window (k_min, k_max) of alpha.
    axes: two Axes (top, bottom) to draw on; made here if None.

    Output: the figure, and {"alpha": {"N": (alpha, SEM), "richardson": (alpha, SEM)}}.
    """
    if axes is None:
        fig, axes = plt.subplots(2, 1, figsize=(8, 8), sharex=True, gridspec_kw=dict(height_ratios=[3, 1.5], hspace=0.05))
    ax, ax_a = axes
    estimates = spectrum_estimates(key, N)
    ks = centres(trusted_k(N))
    alphas, handles, labels = {}, [], []
    names = {"N": r"$\lambda_k(N)$", "richardson": r"Richardson $2\lambda_k(N) - \lambda_k(N/2)$"}
    for name, lam_s in estimates.items():
        alphas[name] = alpha_of(lam_s, k_range)
        rel = lam_s / lam_s[:, :1]  # each sample over its own lambda_1
        k = np.arange(1, rel.shape[1] + 1)
        h, l = _band(ax, k, rel.mean(axis=0), rel.std(axis=0, ddof=1) / np.sqrt(len(rel)), COLOURS[name],
                     rf"{names[name]}: $\alpha$ = {pm(*alphas[name][:2])}")
        handles.append(h), labels.append(l)
        a, a_sem = local_exponents(lam_s, ks)
        _band(ax_a, ks, a, a_sem, COLOURS[name], None)
    # the fit line, on the Richardson mean, with its law written on it
    rel = estimates["richardson"].mean(axis=0)
    rel = rel / rel[0]
    alpha, lnA = fit_alpha(rel, *k_range)
    kf = np.arange(k_range[0], k_range[1] + 1)
    ax.plot(kf, np.exp(lnA) * kf**-alpha, "--", color=COLOURS["fit"], linewidth=4, zorder=0)
    ax.text(kf[0], 0.3 * np.exp(lnA) * kf[0] ** -alpha, rf"$\propto k^{{-\alpha}}$, $k \in [{k_range[0]}, {k_range[1]}]$",
            color=COLOURS["fit"], fontsize=11, ha="left", va="top")
    ax.legend(handles, labels, fontsize=11)
    ax.set_title(setting(key, N), fontsize=11)
    _style(ax, ylabel=r"$\lambda_k / \lambda_1$", xlog=True, ylog=True)
    ax.axvline(trusted_k(N), color="k", linestyle=":", linewidth=1)
    ax.text(trusted_k(N), ax.get_ylim()[0], r"$k = N/30$", rotation=90, va="bottom", ha="right", fontsize=10)
    # the reference line under a(k)
    d = 3 * key["M"] - 7
    ax_a.axhline(1 + 1 / d, color="k", linestyle="--", linewidth=1)
    ax_a.text(ks[0], 1 + 1 / d, rf"$a = 1 + 1/d = {1 + 1 / d:.3g}$, $d = 3M - 7 = {d}$", ha="left", va="top", fontsize=10)
    _style(ax_a, xlabel="rank $k$", ylabel=r"$a(k)$", xlog=True)
    if HIGHLIGHT_UNDECIDED:
        ax_a.yaxis.label.set_backgroundcolor("yellow")
    return ax.figure, {"alpha": alphas}


# r plot


def tail_estimates(key, N, target):
    """The two estimates of (lambda_{s,k}, T_{s,k}(target)) at N: a dict name -> (lambda samples, T samples), names
    as in spectrum_estimates (tails: post_processing.load_tails, richardson_tails); arrays (samples, N) for "N" and
    (samples, N/2) for "richardson"."""
    lam = spectrum_estimates(key, N)
    return {"N": (lam["N"], load_tails(key, N, target)),
            "richardson": (lam["richardson"], richardson_tails(key, N, target))}


def r_of(lam_s, T_s, k_range=K_FIT):
    """(r of the mean lambda and T, black, blue) on the window k_range (post_processing.fit_r): black the SEM of the
    per-sample r, blue the weighted fit's error with the mean sqrt(T)'s SEM as error bars (lambda taken exact)."""
    lam, T = lam_s.mean(axis=0), T_s.mean(axis=0)
    T_sem = T_s.std(axis=0, ddof=1) / np.sqrt(len(T_s))
    r, _ = fit_r(lam, T, *k_range)
    r_s = np.array([fit_r(l, t, *k_range)[0] for l, t in zip(lam_s, T_s)])
    w = slice(k_range[0] - 1, k_range[1])
    blue = weighted_fit(np.log(lam[w]), 0.5 * np.log(T[w]), 0.5 * T_sem[w] / T[w])[2]  # d ln sqrt(T) = dT / 2T
    return r, r_s.std(ddof=1) / np.sqrt(len(lam_s)), blue


def plot_r(key, N=N_DEFAULT, k_range=K_FIT, targets=None, axes=None):
    """The r figure: one column per target (the key's labelled target and K-random); sqrt(T(k)) against lambda_k
    for both estimates with SEM bands and the fit line on the Richardson one; r(k) under it, and for K-random the
    line (a(k) - 1) / (2 a(k)): the r(k) of a pure power law lambda_j = j^(-a) beyond k, where T(k) ~ k^(1 - a) / (a - 1)
    gives sqrt(T(k)) ~ k^((1 - a)/2) = lambda_k^((a - 1) / 2a).

    Inputs:
    N, k_range: as in plot_spectrum.
    targets: the targets to draw, default (key's target, "K-random").
    axes: a (2, len(targets)) array of Axes; made here if None.

    Output: the figure, and {"r": {target: {"N": (r, SEM), "richardson": (r, SEM)}}}.
    """
    targets = targets or (key["target"], "K-random")
    if axes is None:
        fig, axes = plt.subplots(2, len(targets), figsize=(7 * len(targets), 8), squeeze=False,  # the rows have different x
                                 gridspec_kw=dict(height_ratios=[3, 1.5], hspace=0.25, wspace=0.3))
    ks = centres(trusted_k(N))
    names = {"N": r"$\lambda_k(N)$, $T(k)(N)$", "richardson": r"Richardson $2x(N) - x(N/2)$ for $\lambda_k$ and $T(k)$"}
    rs = {}
    for j, target in enumerate(targets):
        ax, ax_r = axes[0, j], axes[1, j]
        estimates = tail_estimates(key, N, target)
        rs[target], handles, labels = {}, [], []
        for name, (lam_s, T_s) in estimates.items():
            rs[target][name] = r_of(lam_s, T_s, k_range)
            x = lam_s.mean(axis=0)
            T, T_err = T_s.mean(axis=0), T_s.std(axis=0, ddof=1) / np.sqrt(len(T_s))
            h, l = _band(ax, x, np.sqrt(T), T_err / (2 * np.sqrt(T)), COLOURS[name],  # d sqrt(T) = dT / (2 sqrt(T))
                         rf"{names[name]}: $r$ = {pm(*rs[target][name][:2])}")
            handles.append(h), labels.append(l)
            r_k, r_k_sem = local_rs(lam_s, T_s, ks)
            _band(ax_r, ks, r_k, r_k_sem, COLOURS[name], None)
            if target == "K-random" and name == "richardson":
                a, a_sem = local_exponents(lam_s, ks)
                ra = lambda a: (a - 1) / (2 * a)  # noqa: E731
                ax_r.plot(ks, ra(a), "--", color="k", linewidth=1)
                ax_r.fill_between(ks, ra(a - a_sem), ra(a + a_sem), color="k", alpha=0.15, linewidth=0)
                ax_r.text(ks[len(ks) // 2], ra(a)[len(ks) // 2], r"$(a(k) - 1)\,/\,2a(k)$ (Richardson)", fontsize=10,
                          va="bottom", ha="left")
        lam_s, T_s = estimates["richardson"]
        r, lnB = fit_r(lam_s.mean(axis=0), T_s.mean(axis=0), *k_range)
        lf = lam_s.mean(axis=0)[k_range[0] - 1 : k_range[1]]
        ax.plot(lf, np.exp(lnB) * lf**r, "--", color=COLOURS["fit"], linewidth=4, zorder=0)
        xm = lf[len(lf) // 2]
        ax.text(xm, 0.8 * np.exp(lnB) * xm**r, rf"$\propto \lambda_k^{{\,r}}$, $k \in [{k_range[0]}, {k_range[1]}]$",
                color=COLOURS["fit"], fontsize=11, ha="left", va="top")
        ax.legend(handles, labels, fontsize=10, loc="upper left")
        ax.set_title(f"target: {target}" + (" (centred)" if target != "K-random" else r" ($p_k = \lambda_k$)"), fontsize=11)
        _style(ax, xlabel=r"$\lambda_k$", ylabel=r"$\sqrt{T(k)}$,  $T(k) := \sum_{j \geq k} p_j$", xlog=True, ylog=True)
        _style(ax_r, xlabel=r"rank $k$", ylabel=r"$r(k)$", xlog=True)
        if HIGHLIGHT_UNDECIDED:
            ax_r.yaxis.label.set_backgroundcolor("yellow")
    fig = axes[0, 0].figure
    fig.suptitle(setting(key, N) + rf", fits and $r(k)$ for $k \leq N/30$", fontsize=11)
    return fig, {"r": rs}


# KRR


def gamma_of(P, table, p_range=P_FIT, n_boot=N_BOOT, seed=BOOT_SEED):
    """(gamma of the mean loss, black, blue) on the window p_range (post_processing.fit_gamma): black the standard
    deviation of gamma over n_boot resamples with replacement of the draws (rows of table, post_processing.krr_table),
    the mean loss refitted each time; blue the weighted fit's error with the mean loss's SEM over the draws as error
    bars."""
    L = np.nanmean(table, axis=0)
    gamma, _ = fit_gamma(P, L, p_range)
    rng = np.random.default_rng(seed)
    boots = [fit_gamma(P, np.nanmean(table[rng.integers(0, len(table), len(table))], axis=0), p_range)[0]
             for _ in range(n_boot)]
    n = (~np.isnan(table)).sum(axis=0)
    sem = np.nanstd(table, axis=0, ddof=1) / np.sqrt(n)
    m = (P >= p_range[0]) & (P <= p_range[1])
    blue = weighted_fit(np.log(P[m]), np.log(L[m]), sem[m] / L[m])[2]
    return gamma, np.std(boots, ddof=1), blue


def local_gammas(P, table, centres_P, n_boot=N_BOOT, seed=BOOT_SEED):
    """gamma(P') at the centres: fit_gamma on the window P'/sqrt(2) <= P'' <= sqrt(2) P' of the mean loss, and its
    bootstrap standard deviation over the draws: two arrays (len(centres_P),)."""
    rng = np.random.default_rng(seed)
    means = [np.nanmean(table, axis=0)] + [np.nanmean(table[rng.integers(0, len(table), len(table))], axis=0)
                                            for _ in range(n_boot)]
    windows = [(c / np.sqrt(2), c * np.sqrt(2)) for c in centres_P]
    enough = [((P >= lo) & (P <= hi)).sum() >= MIN_POINTS for lo, hi in windows]  # NaN where the window is too sparse
    g = np.array([[fit_gamma(P, L, w)[0] if ok else np.nan for w, ok in zip(windows, enough)] for L in means])
    return g[0], g[1:].std(axis=0, ddof=1)


def plot_krr(key, p_range=P_FIT, targets=KRR_TARGETS, axes=None):
    """The KRR figure: the test loss against the training size for each target, with its SEM band and the fit line
    on the window; gamma(P') under it.

    Inputs:
    p_range: the fit window (P_min, P_max) of gamma.
    targets: "thrust" (the key's labelled target) and "K-random", as saved by krr_gpu.
    axes: two Axes (top, bottom); made here if None.

    Output: the figure, and {"gamma": {target: (gamma, SD)}}.
    """
    if axes is None:
        fig, axes = plt.subplots(2, 1, figsize=(8, 8), sharex=True, gridspec_kw=dict(height_ratios=[3, 1.5], hspace=0.05))
    ax, ax_g = axes
    gammas, handles, labels, fit_lines = {}, [], [], []
    for target in targets:
        P, table = krr_table(key, target)
        _, L, SEM, n = KRR_final_loss_fn(key, target)
        gammas[target] = gamma_of(P, table, p_range)
        name = target if target == "K-random" else f"{key['target']} (centred)"
        h, l = _band(ax, P, L, SEM, TARGET_COLOURS[target], rf"{name}: $\gamma$ = {pm(*gammas[target][:2])}")
        handles.append(h), labels.append(l)
        gamma, lnC = fit_gamma(P, L, p_range)
        Pf = P[(P >= p_range[0]) & (P <= p_range[1])]
        ax.plot(Pf, np.exp(lnC) * Pf**-gamma, "--", color=COLOURS["fit"], linewidth=4, zorder=0)
        fit_lines.append((Pf, gamma, lnC))
        cP = np.geomspace(P[0] * np.sqrt(2) * 1.01, P[-1] / np.sqrt(2) / 1.01, 60)
        g, g_sd = local_gammas(P, table, cP)
        _band(ax_g, cP, g, g_sd, TARGET_COLOURS[target], None)
    Pf, gamma, lnC = min(fit_lines, key=lambda f: f[2] - f[1] * np.log(f[0][-1]))  # the label under the fit line lowest at the window's end
    ax.text(Pf[-1], 0.3 * np.exp(lnC) * Pf[-1] ** -gamma, rf"$\propto P'^{{-\gamma}}$, $P' \in [{p_range[0]}, {p_range[1]}]$",
            color=COLOURS["fit"], fontsize=11, ha="right", va="top")
    draws = ", ".join(f"{int(d['n_draws'])} draws to $P' = {int(d['p_max']):,}$" for d in load_krr_draws(key))
    ax.set_title(setting(key) + "\n" + rf"KRR with the NTK, ridge 0; {draws}; {int(load_krr_draws(key)[0]['n_test']):,} test events per draw",
                 fontsize=11)
    ax.legend(handles, labels, fontsize=11)
    _style(ax, ylabel=r"test loss $L(P')$ (mean over the draws)", xlog=True, ylog=True)
    _style(ax_g, xlabel=r"training size $P'$", ylabel=r"$\gamma(P')$", xlog=True)
    if HIGHLIGHT_UNDECIDED:
        ax_g.yaxis.label.set_backgroundcolor("yellow")
    return ax.figure, {"gamma": gammas}


# All of a key


def key_folder(key):
    """The key's plot folder: PLOTS/<event name>/M<M>_<features>_<kernel_name>_<target>_L<depth>."""
    return PLOTS / event_name(key) / f"M{key['M']}_{key['features']}_{kernel_name(key)}_{key['target']}_L{key['depth']}"


BLUE = "<span style='color:blue'>{}</span>"  # blue text in a Markdown cell


def pm2(x, black, blue):
    """'x ± black' with '± blue' after it in blue (Markdown), each uncertainty to one significant digit (pm)."""
    return pm(x, black) + " " + BLUE.format(pm(x, blue).split(" ", 1)[1])


def predicted(alpha, r):
    """2 alpha min(1, r), the KRR exponent the spectrum and the target predict, as (value, black, blue) from alpha's
    and r's (value, black, blue); the uncertainties add in quadrature (alpha and r taken independent)."""
    a, r_ = alpha[0], r[0]
    if r_ >= 1:
        return 2 * a, 2 * alpha[1], 2 * alpha[2]
    return tuple([2 * a * r_] + [2 * np.hypot(r_ * ea, a * er) for ea, er in zip(alpha[1:], r[1:])])


def agrees(x, y, i):
    """'yes' if the error bars i (1 black, 2 blue) of x and y, each (value, black, blue), overlap: |x - y| <= x_i + y_i."""
    return "yes" if abs(x[0] - y[0]) <= x[i] + y[i] else "no"


def estimates_table(exponents):
    """A Markdown table of one key's exponents (the merged dict of the plot functions): a row per estimate of the
    spectrum (eigh = lambda_k(N), Richardson), columns alpha and r per target, each 'value ± black ± blue'."""
    targets = list(exponents["r"])
    rows = ["| | α | " + " | ".join(f"r ({t})" for t in targets) + " |", "|---|---|" + "---|" * len(targets)]
    for est, label in [("N", "eigh (λ_k(N))"), ("richardson", "Richardson")]:
        cells = [pm2(*exponents["alpha"][est])] + [pm2(*exponents["r"][t][est]) for t in targets]
        rows.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def summary_rows(exponents_by_key, estimate="richardson"):
    """One row per (key, target): (name, target, alpha, r, predicted, gamma), each exponent (value, black, blue) of
    the given estimate of the spectrum and the tails; name is the key's name in exponents_by_key."""
    rows = []
    for name, ex in exponents_by_key.items():
        alpha = ex["alpha"][estimate]
        for target, gamma in ex["gamma"].items():
            r = ex["r"][target][estimate]
            rows.append((name, target, alpha, r, predicted(alpha, r), gamma))
    return rows


def summary_table(exponents_by_key, estimate="richardson"):
    """A Markdown table over the keys and targets (summary_rows): alpha, r, the predicted 2 alpha min(1, r), the
    measured gamma, the error (gamma - predicted) / predicted, and whether gamma = 2 alpha min(1, r) up to the error
    bars (agrees), answered in black for the black bars and in blue for the blue ones."""
    rows = ["| sample | target | α | r | 2α min(1, r) | γ (KRR) | error | γ = 2α min(1, r) up to the error bars |",
            "|---|---|---|---|---|---|---|---|"]
    for name, target, alpha, r, pred, gamma in summary_rows(exponents_by_key, estimate):
        err = 100 * (gamma[0] - pred[0]) / pred[0]
        rows.append(f"| {name} | {target} | {pm2(*alpha)} | {pm2(*r)} | {pm2(*pred)} | {pm2(*gamma)} | {err:+.0f}% | "
                    f"{agrees(gamma, pred, 1)} {BLUE.format(agrees(gamma, pred, 2))} |")
    return "\n".join(rows)


def summary_plot(exponents_by_key, estimate="richardson", ax=None):
    """The summary table as a figure: for each (key, target) two points on the x-axis, the predicted 2 alpha min(1, r)
    and the measured gamma, their values on the y-axis with the black error bar and, beside it, the blue one."""
    rows = summary_rows(exponents_by_key, estimate)
    if ax is None:
        _, ax = plt.subplots(figsize=(max(6, 2.2 * len(rows)), 5))
    one_key = len({row[0] for row in rows}) == 1
    labels = []
    for i, (name, target, alpha, r, pred, gamma) in enumerate(rows):
        for j, (val, sym) in enumerate([(pred, r"$2\alpha\min(1, r)$"), (gamma, r"$\gamma$")]):
            x = 2 * i + j
            ax.errorbar(x - 0.08, val[0], val[1], fmt="o", color="k", capsize=4, label="black error bar" if x == 0 else None)
            ax.errorbar(x + 0.08, val[0], val[2], fmt="o", color="blue", capsize=4, label="blue error bar" if x == 0 else None)
            labels.append((target if one_key else f"{name}\n{target}") + "\n" + sym)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("exponent", fontsize=12)
    ax.set_title(("estimate: " + {"N": r"eigh, $\lambda_k(N)$", "richardson": "Richardson"}[estimate]
                  + (", " + next(iter(exponents_by_key)) if one_key else "")), fontsize=10)
    ax.legend(fontsize=10)
    ax.grid(True, axis="y", alpha=0.3)
    return ax.figure


def save_all(key, N=N_DEFAULT, k_range=K_FIT, p_range=P_FIT, folder=None):
    """Writes spectrum, r and krr (.pdf and .png), exponents.json and exponents.md into the key's folder (key_folder,
    or folder); returns the exponents dict. A figure whose files are not there yet (a key that ran only some steps)
    is skipped and said so, and the tables hold what was drawn."""
    folder = Path(folder) if folder else key_folder(key)
    folder.mkdir(parents=True, exist_ok=True)
    exponents = {}
    for name, (fn, kw) in {"spectrum": (plot_spectrum, dict(N=N, k_range=k_range)),
                           "r": (plot_r, dict(N=N, k_range=k_range)),
                           "krr": (plot_krr, dict(p_range=p_range))}.items():
        try:
            fig, ex = fn(key, **kw)
        except FileNotFoundError as missing:
            print(f"{name}: skipped, no data yet ({missing.filename})")
            continue
        exponents.update(ex)
        fig.savefig(folder / f"{name}.pdf", bbox_inches="tight")
        fig.savefig(folder / f"{name}.png", bbox_inches="tight", dpi=150)
        plt.close(fig)
    (folder / "exponents.json").write_text(json.dumps(
        dict(N=N, k_range=list(k_range), p_range=list(p_range), exponents=exponents), indent=1, default=float))
    tables = [estimates_table(exponents)] if "alpha" in exponents and "r" in exponents else []
    if {"alpha", "r", "gamma"} <= set(exponents):
        tables.append(summary_table({key_folder(key).name: exponents}))
    (folder / "exponents.md").write_text(
        f"N = {N:,}; α and r fitted on k ∈ [{k_range[0]}, {k_range[1]}], γ on P' ∈ [{p_range[0]}, {p_range[1]}]; "
        "value ± black ± blue (module docstring)\n\n" + "\n\n".join(tables) + "\n")
    return exponents
