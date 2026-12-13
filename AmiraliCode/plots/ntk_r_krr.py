"""The figures of one event type, from its saved files: the NTK spectrum, the r plots, the KRR learning curve, their
local exponents, the exponent tables, and the local exponents of the three laws on one axis.

Each figure is one panel at printed size (plots/style.py), with the setting as the legend's title. The curves are
the means over the samples (spectra, tails) or the draws (KRR) with their SEM bands:
    spectrum:     lambda_k / lambda_1 against k, all N modes, with the line k = N/30 (the trusted range) and the
                  power-law fit lambda_k = A k^(-alpha) on the default window (post_processing.fit_alpha);
    local alpha:  a(k) under it, for k <= N/30 (post_processing.local_alpha);
    r plot:       sqrt(T(k)) against lambda_k for one target, all N modes, the line k = N/30, and the fit
                  sqrt(T(k)) = B lambda_k^r (post_processing.fit_r);
    local r:      r(k) for k <= N/30 (post_processing.local_r);
    KRR:          the test loss L(P') against the training size P' for each target, with gamma of L = C P'^(-gamma)
                  (post_processing.fit_gamma);
    local gamma:  gamma(P') under it, fitted on P'/sqrt(2) <= P'' <= sqrt(2) P' (post_processing.local_gamma);
    exponents:    the local exponents of the three laws on one axis, k and P' identified (k = P'): gamma(P') and
                  2 a(k) r(k) for each target, and for K-random also 2 a(k) r_a(k) = a(k) - 1 with
                  r_a(k) = (a(k) - 1) / 2 a(k), the r of a pure power law of exponent a(k) beyond k.
Two estimates of the spectrum and the tails are drawn and fitted at the largest sample size N: lambda_k(N) (all N
modes) and the Richardson extrapolation 2 lambda_k(N) - lambda_k(N/2) (post_processing.richardson_samples, N/2 modes),
the one nearer the N -> infinity spectrum; the fit line is drawn on the Richardson one. The same two estimates at the
next size N_FAINT are drawn faint, in the same colours. The exponents plot uses the Richardson estimates.

An exponent is written with two decimals, and its uncertainty in parentheses on the last digit only when it is above
0.01: 0.23, 0.23(1) for 0.23 +- 0.01, 0.23(10) for 0.23 +- 0.10 (exponent). The uncertainty is the larger of the two
of post_processing (over the samples, and of the fit); the bands of the local exponents are the larger one too. The
tables give the value and both.

save_all(key) writes every figure (pdf and png) and the tables into plots/NTK-r-KRR/<event name>/<M, features,
kernel, target, depth>/{NTK, r/<target>, KRR, exponents, misc}/; the notebook notebooks/NTK-r-KRR.ipynb shows the same
figures for a list of keys with windows of its choice.
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # AmiraliCode, so that this file imports its modules from anywhere

from keys import KRR_TARGETS, NTK_SAMPLES, NTK_SIZES, event_name, kernel_name, paths  # noqa: E402
from plots import style  # noqa: E402
from post_processing import (KRR_final_loss_fn, alpha_with_uncertainties, fit_alpha, fit_gamma, fit_r,  # noqa: E402
                             gamma_with_uncertainties, krr_table, load_krr_draws, load_spectra, load_tails, local_alpha,
                             local_gamma, local_r, r_with_uncertainties, richardson_samples, richardson_tails,
                             sem_over_rows, window_centres)
from spectrum import trusted_k  # noqa: E402

PLOTS = Path(__file__).resolve().parent / "NTK-r-KRR"  # where save_all writes
N_DEFAULT, N_FAINT = NTK_SIZES[0], NTK_SIZES[1]  # the sample size the figures show, and the one drawn faint
K_FIT = (50, 1000)  # the fit window of alpha and r: ranks k_min <= k <= k_max
P_FIT = (50, 1000)  # the fit window of gamma: checkpoints P_min <= P' <= P_max
UNC_SHOWN = 0.01  # an exponent's uncertainty is written only above this
PROCESS = {"Zqq": r"$Z \to q\bar q$"}  # the process field of a key, in words
COLOURS = {"N": style.BLUE, "richardson": style.ORANGE}  # the two estimates
TARGET_COLOURS = {"thrust": style.BLUE, "K-random": style.GREEN}  # the KRR curves and the exponents plot
ESTIMATE = {"N": r"$\lambda_k(N)$, $T(k)(N)$", "richardson": r"Richardson: $2x(N) - x(N/2)$"}  # legend entries
FAINT = 0.3  # the alpha of the N_FAINT curves
TAIL = r"\sqrt{T(k)}"


# Text


def exponent(x, *uncertainties):
    """An exponent with two decimals, and the largest of its uncertainties in parentheses on the last digit when it
    is above UNC_SHOWN: exponent(0.234, 0.003) = '0.23', exponent(0.234, 0.012, 0.003) = '0.23(1)',
    exponent(0.234, 0.1) = '0.23(10)'."""
    u = max(uncertainties) if uncertainties else 0.0
    text = f"{x:.2f}"
    if u > UNC_SHOWN:
        text += f"({round(100 * u)})"
    return text


def setting(key, N=None, faint=True):
    """The key in words, for a legend's title: process, energy, alpha_s, quark masses; M, features and their
    normalization, depth, sigma_b^2; and, if given, N with the number of samples (and the faint size, if faint)."""
    process = PROCESS.get(key["process"], key["process"])
    running = "running" if key["alpha_s_running"] else "fixed"
    masses = "massless" if key["massless"] else "massive"
    norm = {"none": "standardized", "1": "normalized to 1", "sqrt_n0": r"normalized to $\sqrt{n_0}$"}[key["normalize"]]
    lines = [rf"{process} at $\sqrt{{s}} = {key['ecm']}$ GeV, $\alpha_s = {key['alpha_s']}$ {running}, {masses} quarks",
             rf"$M = {key['M']}$, {key['features']} {norm}, NTK $L = {key['depth']}$, $\sigma_b^2 = {key['sb2']:g}$"]
    if N is not None:
        lines.append(rf"$N = {N:,}$ ({NTK_SAMPLES} samples)" + (rf", faint: $N = {N_FAINT:,}$" if faint else ""))
    return "\n".join(lines)


def _band(ax, x, y, err, colour, alpha=1.0, ls="-"):
    """A line with its SEM band; the legend handle (band, line) is one entry (style.banded)."""
    line, = ax.plot(x, y, color=colour, ls=ls, alpha=alpha)
    band = ax.fill_between(x, y - err, y + err, color=colour, alpha=style.BAND_ALPHA * alpha, lw=0)
    return style.banded(line, band)


def _vline(ax, x, label):
    """A dashed vertical line at x, labelled on the plot next to it."""
    ax.axvline(x, color="k", ls="--", lw=1)
    ax.text(x * 1.05, 0.97, label, color="k", fontsize=8, ha="left", va="top", rotation=90, transform=ax.get_xaxis_transform())


def _hline(ax, y, label):
    """A dotted horizontal line at y, labelled on the plot under its left end, if y is inside the axis."""
    lo, hi = ax.get_ylim()
    if not lo < y < hi:
        return
    ax.axhline(y, color="k", ls=":", lw=1)
    ax.text(0.02, y, label, color="k", fontsize=8, ha="left", va="top", transform=ax.get_yaxis_transform())


def _legend(ax, handles, labels, title, loc):
    """The legend at loc, with the axis stretched (up to 60%, away from the data) until no curve runs under it."""
    legend = ax.legend(handles, labels, title=title, loc=loc, **style.LEGEND)
    for _ in range(12):
        ax.figure.canvas.draw()
        box = legend.get_window_extent()
        points = np.concatenate([ax.transData.transform(np.column_stack(line.get_data())) for line in ax.lines])
        if not np.any((box.x0 <= points[:, 0]) & (points[:, 0] <= box.x1) & (box.y0 <= points[:, 1]) & (points[:, 1] <= box.y1)):
            break
        lo, hi = ax.get_ylim()  # stretched in the axis' own scale: by a factor on a log axis
        if ax.get_yscale() == "log":
            lo, hi = np.log10(lo), np.log10(hi)
        step = 0.05 * (hi - lo)
        lo, hi = (lo, hi + step) if "upper" in loc or loc == "best" else (lo - step, hi)
        ax.set_ylim(*(10**lo, 10**hi) if ax.get_yscale() == "log" else (lo, hi))
    return legend


def _has_files(key, N):
    """Whether the spectra and both targets' tails of the sample size N and its half are saved."""
    p = paths(key)
    folders = [p["spectra"]] + [p["tails"] / t for t in (key["target"], "K-random")]
    return all((d / f"L{key['depth']}_N{n}_s{s}.npy").exists() for d in folders for n in (N, N // 2) for s in range(NTK_SAMPLES))


# Spectrum


def spectrum_estimates(key, N):
    """The two estimates of the spectrum at N: a dict name -> array lambda_{s,k}, (samples, N) for "N", lambda_k(N)
    (post_processing.load_spectra), and (samples, N/2) for "richardson", its Richardson extrapolation."""
    return {"N": load_spectra(key, N), "richardson": richardson_samples(key, N)}


def plot_spectrum(key, N=N_DEFAULT, k_range=K_FIT, ax=None):
    """The spectrum figure: lambda_k / lambda_1 of both estimates at N (all modes, SEM bands), the same at N_FAINT
    faint, the fit line on the Richardson estimate, and the line k = N/30.

    Inputs:
    N: the sample size (one of NTK_SIZES).
    k_range: the fit window (k_min, k_max) of alpha.
    ax: the Axes to draw on; made here if None.

    Output: the figure, and {"alpha": {"N": (alpha, over the samples, of the fit), "richardson": ...}}.
    """
    if ax is None:
        _, ax = style.figure()
    alphas, handles, labels = {}, [], []
    for n, faint in ((N, 1.0), (N_FAINT, FAINT)):
        if faint < 1 and not _has_files(key, n):
            continue
        for name, lam_s in spectrum_estimates(key, n).items():
            rel = lam_s / lam_s[:, :1]  # each sample over its own lambda_1
            k = np.arange(1, rel.shape[1] + 1)
            h = _band(ax, k, rel.mean(axis=0), sem_over_rows(rel), COLOURS[name], faint)
            if faint == 1:
                alphas[name] = alpha_with_uncertainties(lam_s, *k_range)
                handles.append(h), labels.append(ESTIMATE[name].replace(r", $T(k)(N)$", ""))
    rel = spectrum_estimates(key, N)["richardson"].mean(axis=0)
    rel = rel / rel[0]
    alpha, lnA = fit_alpha(rel, *k_range)
    kf = np.arange(k_range[0], k_range[1] + 1)
    handles.append(ax.plot(kf, np.exp(lnA) * kf**-alpha, "--", color=style.FIT, lw=style.FIT_LW, zorder=1)[0])
    labels.append(rf"fit: $\alpha$ = {exponent(*alphas['richardson'])}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("mode $k$")
    ax.set_ylabel(r"$\lambda_k / \lambda_1$")
    _vline(ax, trusted_k(N), r"$k = N/30$")
    _legend(ax, handles, labels, setting(key, N), "lower left")
    return ax.figure, {"alpha": alphas}


def plot_local_alpha(key, N=N_DEFAULT, ax=None):
    """The local exponent a(k) of both estimates for k <= N/30, the same at N_FAINT faint, and the reference line
    a = 1 + 1/d: the decay lambda_k ~ k^(-(1 + 1/d)) of the ReLU NTK's eigenvalues on inputs that fill a d-dimensional
    manifold, with d = 3M - 7 the dimension of the M-parton phase space (3M momentum components, minus 4 for the
    total energy and momentum, minus 3 rotations). Output: the figure."""
    if ax is None:
        _, ax = style.figure()
    handles, labels = [], []
    for n, faint in ((N, 1.0), (N_FAINT, FAINT)):
        if faint < 1 and not _has_files(key, n):
            continue
        ks = window_centres(trusted_k(n))
        for name, lam_s in spectrum_estimates(key, n).items():
            a, a_u, a_f = local_alpha(lam_s, ks)
            h = _band(ax, ks, a, np.maximum(a_u, a_f), COLOURS[name], faint)
            if faint == 1:
                handles.append(h), labels.append(ESTIMATE[name].replace(r", $T(k)(N)$", ""))
    ax.set_xscale("log")
    ax.set_xlabel("mode $k$")
    ax.set_ylabel(r"$a(k) := -\,d\ln\lambda_k\,/\,d\ln k$")
    _legend(ax, handles, labels, setting(key, N) + r", $k \leq N/30$", "best")
    d = 3 * key["M"] - 7
    _hline(ax, 1 + 1 / d, rf"$a = 1 + 1/d = {1 + 1 / d:.3g}$, $d = 3M - 7 = {d}$")
    return ax.figure


# r plots


def tail_estimates(key, N, target):
    """The two estimates of (lambda_{s,k}, T_{s,k}(target)) at N: a dict name -> (lambda samples, T samples), names
    as in spectrum_estimates (tails: post_processing.load_tails, richardson_tails); arrays (samples, N) for "N" and
    (samples, N/2) for "richardson"."""
    lam = spectrum_estimates(key, N)
    return {"N": (lam["N"], load_tails(key, N, target)),
            "richardson": (lam["richardson"], richardson_tails(key, N, target))}


def target_name(key, target):
    return "K-random, $p_j = \\lambda_j$" if target == "K-random" else f"target: {target} (centred)"


def plot_r(key, target, N=N_DEFAULT, k_range=K_FIT, ax=None):
    """The r figure of one target: sqrt(T(k)) against lambda_k for both estimates at N (all modes, SEM bands), the
    same at N_FAINT faint, the fit line on the Richardson estimate, and the line k = N/30.

    Inputs:
    target: the key's labelled target, or "K-random".
    N, k_range, ax: as in plot_spectrum.

    Output: the figure, and {"r": {target: {"N": (r, over the samples, of the fit), "richardson": ...}}}.
    """
    if ax is None:
        _, ax = style.figure()
    rs, handles, labels = {}, [], []
    for n, faint in ((N, 1.0), (N_FAINT, FAINT)):
        if faint < 1 and not _has_files(key, n):
            continue
        for name, (lam_s, T_s) in tail_estimates(key, n, target).items():
            T = T_s.mean(axis=0)
            h = _band(ax, lam_s.mean(axis=0), np.sqrt(T), sem_over_rows(T_s) / (2 * np.sqrt(T)), COLOURS[name], faint)  # d sqrt(T) = dT / 2 sqrt(T)
            if faint == 1:
                rs[name] = r_with_uncertainties(lam_s, T_s, *k_range)
                handles.append(h), labels.append(ESTIMATE[name])
    lam_s, T_s = tail_estimates(key, N, target)["richardson"]
    r, lnB = fit_r(lam_s.mean(axis=0), T_s.mean(axis=0), *k_range)
    lf = lam_s.mean(axis=0)[k_range[0] - 1 : k_range[1]]
    handles.append(ax.plot(lf, np.exp(lnB) * lf**r, "--", color=style.FIT, lw=style.FIT_LW, zorder=1)[0])
    labels.append(rf"fit: $r$ = {exponent(*rs['richardson'])}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$\lambda_k$")
    ax.set_ylabel(rf"${TAIL}$,  $T(k) := \sum_{{j \geq k}} p_j$")
    _vline(ax, lam_s.mean(axis=0)[trusted_k(N) - 1], r"$k = N/30$")
    _legend(ax, handles, labels, setting(key, N) + "\n" + target_name(key, target), "lower right")
    return ax.figure, {"r": {target: rs}}


def plot_local_r(key, target, N=N_DEFAULT, ax=None):
    """The local exponent r(k) of one target for both estimates, k <= N/30, the same at N_FAINT faint; for K-random
    also r_a(k) = (a(k) - 1) / 2 a(k) (dashed): the r(k) of a pure power law lambda_j = j^(-a) beyond k, where
    T(k) ~ k^(1 - a) / (a - 1) gives sqrt(T(k)) ~ k^((1 - a)/2) = lambda_k^((a - 1) / 2a); and, for K-random, the line
    r = 1 / (2 (d + 1)), the r_a of a = 1 + 1/d with d = 3M - 7 (1/6 at M = 3). Output: the figure."""
    if ax is None:
        _, ax = style.figure()
    handles, labels = [], []
    for n, faint in ((N, 1.0), (N_FAINT, FAINT)):
        if faint < 1 and not _has_files(key, n):
            continue
        ks = window_centres(trusted_k(n))
        for name, (lam_s, T_s) in tail_estimates(key, n, target).items():
            r_k, r_u, r_f = local_r(lam_s, T_s, ks)
            h = _band(ax, ks, r_k, np.maximum(r_u, r_f), COLOURS[name], faint)
            if faint == 1:
                handles.append(h), labels.append(ESTIMATE[name])
            if target == "K-random":
                a, a_u, a_f = local_alpha(lam_s, ks)
                a_sem = np.maximum(a_u, a_f)
                ra = lambda a: (a - 1) / (2 * a)  # noqa: E731
                h = _band(ax, ks, ra(a), (ra(a + a_sem) - ra(a - a_sem)) / 2, COLOURS[name], faint, ls="--")
                if faint == 1:
                    handles.append(h), labels.append(rf"$r_a(k) := (a(k) - 1)\,/\,2a(k)$, {ESTIMATE[name].split(':')[0]}")
    ax.set_xscale("log")
    ax.set_xlabel("mode $k$")
    ax.set_ylabel(rf"$r(k) := d\ln{TAIL}\,/\,d\ln\lambda_k$")
    _legend(ax, handles, labels, setting(key, N) + r", $k \leq N/30$" + "\n" + target_name(key, target), "best")
    if target == "K-random":
        d = 3 * key["M"] - 7
        _hline(ax, 1 / (2 * (d + 1)), rf"$r_a$ of $a = 1 + 1/d$, $d = {d}$")
    return ax.figure


# KRR


def gamma_centres(P):
    """The centres P' of the local-gamma windows: 60 geometric points between the checkpoints' ends."""
    return np.geomspace(P[0] * np.sqrt(2) * 1.01, P[-1] / np.sqrt(2) / 1.01, 60)


def krr_name(key, target):
    return target if target == "K-random" else f"{key['target']} (centred)"


def plot_krr(key, p_range=P_FIT, targets=KRR_TARGETS, ax=None):
    """The KRR figure: the test loss against the training size for each target, SEM bands, the fit lines on the
    window.

    Inputs:
    p_range: the fit window (P_min, P_max) of gamma.
    targets: "thrust" (the key's labelled target) and "K-random", as saved by krr_gpu.
    ax: the Axes to draw on; made here if None.

    Output: the figure, and {"gamma": {target: (gamma, over the draws, of the fit)}}, the labelled target under its name.
    """
    if ax is None:
        _, ax = style.figure()
    gammas, handles, labels = {}, [], []
    for target in targets:
        P, table = krr_table(key, target)
        _, L, SEM, _ = KRR_final_loss_fn(key, target)
        name = key["target"] if target == "thrust" else target  # gammas keyed as r is, by the target's own name
        gammas[name] = gamma_with_uncertainties(P, table, p_range)
        handles.append(_band(ax, P, L, SEM, TARGET_COLOURS[target]))
        labels.append(rf"{krr_name(key, target)}, fit: $\gamma$ = {exponent(*gammas[name])}")
        gamma, lnC = fit_gamma(P, L, p_range)
        Pf = P[(P >= p_range[0]) & (P <= p_range[1])]
        ax.plot(Pf, np.exp(lnC) * Pf**-gamma, "--", color=style.FIT, lw=style.FIT_LW, zorder=1)
    draws = ", ".join(f"{int(d['n_draws'])} draws to $P' = {int(d['p_max']):,}$" for d in load_krr_draws(key))
    draws = f"KRR, ridge 0; {int(load_krr_draws(key)[0]['n_test']):,} test events per draw\n{draws}"
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("training size $P'$")
    ax.set_ylabel("test loss $L(P')$")
    _legend(ax, handles, labels, setting(key) + "\n" + draws, "upper right")
    return ax.figure, {"gamma": gammas}


def plot_local_gamma(key, targets=KRR_TARGETS, ax=None):
    """gamma(P') for each target with its band, the larger of its two uncertainties (post_processing.local_gamma).
    Output: the figure."""
    if ax is None:
        _, ax = style.figure()
    handles, labels = [], []
    for target in targets:
        P, table = krr_table(key, target)
        cP = gamma_centres(P)
        g, g_u, g_f = local_gamma(P, table, cP)
        handles.append(_band(ax, cP, g, np.maximum(g_u, g_f), TARGET_COLOURS[target]))
        labels.append(krr_name(key, target))
    ax.set_xscale("log")
    ax.set_xlabel("training size $P'$")
    ax.set_ylabel(r"$\gamma(P') := -\,d\ln L\,/\,d\ln P'$")
    _legend(ax, handles, labels, setting(key) + "\nKRR, ridge 0", "best")
    return ax.figure


# The local exponents of the three laws on one axis


def plot_exponents(key, N=N_DEFAULT, targets=KRR_TARGETS, ax=None):
    """gamma(P') and 2 a(k) r(k) for each target, and for K-random also 2 a(k) r_a(k) = a(k) - 1 with
    r_a(k) = (a(k) - 1) / 2 a(k), against one axis where the mode k and the training size P' are identified
    (k = P'); a(k) and r(k) from the Richardson estimates at N, k <= N/30.
    Output: the figure."""
    if ax is None:
        _, ax = style.figure()
    handles, labels = [], []
    ks = window_centres(trusted_k(N))
    lam_s = richardson_samples(key, N)
    a, a_u, a_f = local_alpha(lam_s, ks)
    a_sem = np.maximum(a_u, a_f)
    for target in targets:
        c = TARGET_COLOURS[target]
        P, table = krr_table(key, target)
        cP = gamma_centres(P)
        g, g_u, g_f = local_gamma(P, table, cP)
        handles.append(_band(ax, cP, g, np.maximum(g_u, g_f), c))
        labels.append(rf"{krr_name(key, target)}: $\gamma(P')$")
        r_k, r_u, r_f = local_r(lam_s, richardson_tails(key, N, target), ks)
        r_sem = np.maximum(r_u, r_f)
        handles.append(_band(ax, ks, 2 * a * r_k, 2 * np.hypot(r_k * a_sem, a * r_sem), c, ls="--"))
        labels.append(rf"{krr_name(key, target)}: $2a(k)\,r(k)$")
        if target == "K-random":
            handles.append(_band(ax, ks, a - 1, a_sem, c, ls=":"))
            labels.append(rf"{krr_name(key, target)}: $2a(k)\,r_a(k) = a(k) - 1$, $r_a := (a - 1)/2a$")
    ax.set_xscale("log")
    ax.set_xlabel("mode $k$ = training size $P'$")
    ax.set_ylabel("local exponent")
    _legend(ax, handles, labels, setting(key, N, faint=False) + r"; Richardson, $k \leq N/30$", "best")
    return ax.figure


# The two uncertainties of each local exponent (saved under misc/)


def plot_uncertainties(key, N=N_DEFAULT, targets=KRR_TARGETS):
    """Three panels, the two uncertainties of each local exponent against its variable (post_processing: over the
    samples, solid; of the fit, dashed), Richardson estimates at N: a(k); r(k) per target; gamma(P') per target.
    Output: the figure."""
    fig, axes = style.figure(width=2 * style.WIDTH, aspect=0.3, ncols=3)
    ks = window_centres(trusted_k(N))
    lam_s = richardson_samples(key, N)
    ax = axes[0]
    a, a_u, a_f = local_alpha(lam_s, ks)
    ax.plot(ks, a_u, color=COLOURS["richardson"], label="over the samples (SEM of the per-sample fits)")
    ax.plot(ks, a_f, color=COLOURS["richardson"], ls="--", label="of the fit (weighted by the mean's SEM)")
    ax.set_xlabel("mode $k$")
    ax.set_ylabel("uncertainty of $a(k)$")
    ax = axes[1]
    for target in targets:
        r_k, r_u, r_f = local_r(lam_s, richardson_tails(key, N, target), ks)
        ax.plot(ks, r_u, color=TARGET_COLOURS[target], label=f"{krr_name(key, target)}: over the samples")
        ax.plot(ks, r_f, color=TARGET_COLOURS[target], ls="--", label=f"{krr_name(key, target)}: of the fit")
    ax.set_xlabel("mode $k$")
    ax.set_ylabel("uncertainty of $r(k)$")
    ax = axes[2]
    for target in targets:
        P, table = krr_table(key, target)
        cP = gamma_centres(P)
        g, g_u, g_f = local_gamma(P, table, cP)
        ax.plot(cP, g_u, color=TARGET_COLOURS[target], label=f"{krr_name(key, target)}: over the draws")
        ax.plot(cP, g_f, color=TARGET_COLOURS[target], ls="--", label=f"{krr_name(key, target)}: of the fit")
    ax.set_xlabel("training size $P'$")
    ax.set_ylabel(r"uncertainty of $\gamma(P')$")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.legend(loc="best", fontsize=7)
    fig.suptitle(setting(key, N, faint=False) + "; Richardson", fontsize=8)
    return fig


# Tables and all of a key


def key_folder(key):
    """The key's plot folder: PLOTS/<event name>/M<M>_<features>_<kernel_name>_<target>_L<depth>."""
    return PLOTS / event_name(key) / f"M{key['M']}_{key['features']}_{kernel_name(key)}_{key['target']}_L{key['depth']}"


def predicted(alpha, r):
    """2 alpha min(1, r), the KRR exponent the spectrum and the target predict, as (value, over the samples, of the
    fit) from alpha's and r's; the uncertainties add in quadrature (alpha and r taken independent)."""
    a, r_ = alpha[0], r[0]
    if r_ >= 1:
        return 2 * a, 2 * alpha[1], 2 * alpha[2]
    return tuple([2 * a * r_] + [2 * np.hypot(r_ * ea, a * er) for ea, er in zip(alpha[1:], r[1:])])


def cell(x, u_samples, u_fit):
    """An exponent's table cell: 'value(unc)  [over the samples, of the fit]' with the two uncertainties to one
    significant digit."""
    return f"{exponent(x, u_samples, u_fit)}  [{u_samples:.1g}, {u_fit:.1g}]"


def estimates_table(exponents, N):
    """The exponents of the spectrum and the tails at N as Markdown rows: a row per estimate, columns alpha and r per
    target, each cell by `cell`."""
    targets = list(exponents["r"])
    rows = [f"| N = {N:,} | α | " + " | ".join(f"r ({t})" for t in targets) + " |", "|---|---|" + "---|" * len(targets)]
    for est, label in [("N", "λ_k(N)"), ("richardson", "Richardson")]:
        rows.append(f"| {label} | " + " | ".join([cell(*exponents["alpha"][est])] + [cell(*exponents["r"][t][est]) for t in targets]) + " |")
    return "\n".join(rows)


def summary_table(exponents, estimate="richardson"):
    """A Markdown table, a row per target: alpha, r, the predicted 2 alpha min(1, r), the measured gamma, and the
    error (gamma - predicted) / predicted; alpha and r of the given estimate."""
    rows = ["| target | α | r | 2α min(1, r) | γ (KRR) | error |", "|---|---|---|---|---|---|"]
    for target, gamma in exponents["gamma"].items():
        alpha, r = exponents["alpha"][estimate], exponents["r"][target][estimate]  # both keyed by the target's name
        pred = predicted(alpha, r)
        rows.append(f"| {target} | {cell(*alpha)} | {cell(*r)} | {cell(*pred)} | {cell(*gamma)} | "
                    f"{100 * (gamma[0] - pred[0]) / pred[0]:+.0f}% |")
    return "\n".join(rows)


def table_figure(markdown, title=None):
    """A Markdown table (rows '| a | b |', the second row the rule) drawn as a figure in the style of the plots."""
    lines = [l for l in markdown.strip().split("\n") if not set(l) <= set("|-")]
    cells = [[c.strip() for c in l.strip("|").split("|")] for l in lines]
    fig, ax = style.figure(width=1.4 * style.WIDTH, aspect=0.06 + 0.05 * len(cells))
    ax.axis("off")
    table = ax.table(cellText=cells[1:], colLabels=cells[0], loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.auto_set_column_width(range(len(cells[0])))
    for (i, _), c in table.get_celld().items():
        c.set_linewidth(0.6 if i == 0 else 0)
        c.set_height(1 / (len(cells) + 1))
    if title:
        ax.set_title(title, fontsize=8)
    return fig


def save_all(key, N=N_DEFAULT, k_range=K_FIT, p_range=P_FIT, folder=None):
    """Writes every figure (.pdf and .png) and the tables (as figures, exponents.json and exponents.md) into the key's
    folder (key_folder, or folder) under NTK/, r/<target>/, KRR/ and exponents/; returns the exponents dict. A figure
    whose files are not there yet (a key that ran only some steps) is skipped and said so."""
    folder = Path(folder) if folder else key_folder(key)
    exponents, targets = {}, (key["target"], "K-random")
    figures = {"NTK/spectrum": (plot_spectrum, dict(N=N, k_range=k_range)), "NTK/local_alpha": (plot_local_alpha, dict(N=N)),
               "KRR/krr": (plot_krr, dict(p_range=p_range)), "KRR/local_gamma": (plot_local_gamma, {}),
               "exponents/local_exponents": (plot_exponents, dict(N=N)), "misc/uncertainties": (plot_uncertainties, dict(N=N))}
    for t in targets:
        figures[f"r/{t}/r_plot"] = (plot_r, dict(target=t, N=N, k_range=k_range))
        figures[f"r/{t}/r_local"] = (plot_local_r, dict(target=t, N=N))
    for name, (fn, kw) in figures.items():
        try:
            out = fn(key, **kw)
        except FileNotFoundError as missing:
            print(f"{name}: skipped, no data yet ({missing.filename})")
            continue
        fig = out[0] if isinstance(out, tuple) else out
        if isinstance(out, tuple):
            for k, v in out[1].items():
                exponents.setdefault(k, {}).update(v)
        _save(fig, folder / name)
    tables = {}
    if "alpha" in exponents and "r" in exponents:
        tables["NTK/alpha_r_table"] = estimates_table(exponents, N)
    if {"alpha", "r", "gamma"} <= set(exponents):
        tables["exponents/summary_table"] = summary_table(exponents)
    head = (f"{key_folder(key).name}: N = {N:,}; α and r fitted on k ∈ [{k_range[0]}, {k_range[1]}], γ on P' ∈ [{p_range[0]}, {p_range[1]}]\n"
            "value(uncertainty) [over the samples, of the fit]; Richardson estimates in the summary")
    for name, md in tables.items():
        _save(table_figure(md, head), folder / name)
    (folder / "exponents").mkdir(parents=True, exist_ok=True)
    (folder / "exponents/exponents.json").write_text(json.dumps(
        dict(N=N, k_range=list(k_range), p_range=list(p_range), exponents=exponents), indent=1, default=float))
    (folder / "exponents/exponents.md").write_text(head + "\n\n" + "\n\n".join(tables.values()) + "\n")
    return exponents


def _save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"))
    plt.close(fig)
