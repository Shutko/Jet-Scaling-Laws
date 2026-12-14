"""Two figures of an event type next to its Gaussian counterparts and the uniform events, from their saved files: the
NTK spectrum lambda_k (left) with d_eff(a(k)) = 1 / (a(k) - 1) from its local exponent (right), one colour per set; and the covariance spectrum of
the inputs of the events and of the uniform events. Figures of a narrative: they go into their own named folder,
plots/GaussianAndCov/, not into plots/pdf, plots/png or plots/by-plot-type.

The sets: the events of a key (the base key), their m-Gaussians and full Gaussian (GaussianAndCov/gaussian.py: the
base key with gauss = m or "full") and the uniform events at the same M (gen_uniform.py: the base key with
process = "uniform"). Each set's spectrum is the Richardson estimate 2 lambda_k(N) - lambda_k(N/2) of the largest
sample size N, averaged over the NTK_SAMPLES samples (post_processing.richardson_samples):
    left:   lambda_k against k up to the set's trusted range (post_processing.trusted_range: where the Richardson
            estimate at N departs, measured from the next size down), with its SEM band; nothing beyond it;
    right:  d_eff(a(k)) = 1 / (a(k) - 1), a(k) := -d ln lambda_k / d ln k the local exponent over the window
            k / sqrt(2) <= k' <= sqrt(2) k (post_processing.local_alpha), at the window centres from K_FIRST (below it a
            window holds too few modes) up to the local exponents' own trusted range, with its band, the larger of
            a(k)'s two uncertainties (the SEM over the samples, the fit's error) carried through, u / (a - 1)^2. The
            Weyl law's lambda_k ~ k^(-(1 + 1/d)) gives d_eff = d for inputs that fill d dimensions: d = 3M - 7 for the
            events (both kinds), d = m for the m-Gaussian, drawn as dashed lines; the full Gaussian has no line. The
            title is the setting alone (two lines).
A set whose spectra are not saved yet is left out and said so.

The covariance figure: lambda_k, the k-th largest eigenvalue of the covariance of the standardized inputs of COV_N
events (GaussianAndCov/cov_spectrum.py), averaged over the NTK_SAMPLES samples with its SEM as error bars, for the
events and the uniform events, k up to K_COV; the rounding floor EPS^2 lambda_1 (the SVD's precision; the larger
lambda_1 of the two sets) is drawn dashed, and the eigenvalues under it, which are rounding, faint, up to N_UNDER
ranks below the last one above it.

plot(base_key) and plot_cov(base_key) draw the figures; save(base_key) writes both as spectrum_alpha and cov_spectrum
(.pdf and .png side by side) into plots/GaussianAndCov/<base event name>/<M, features, kernel, depth>/. From the command line,
the base key's flags (keys.key_from_args, --gauss not among them) with --ms (the Gaussians' m, default
1 2 3 4 40 full) and --no-uniform:
    python plots/ntk_vs_gaussians.py --process Zqq ... --sb2 0.1 --ms 1 2 3 4 40 full
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, NullFormatter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # AmiraliCode, so that this file imports its modules from anywhere

from GaussianAndCov.cov_spectrum import COV_N, load_cov_spectrum  # noqa: E402
from keys import NTK_SAMPLES, NTK_SIZES, event_name, kernel_name, key_from_args, key_of  # noqa: E402
from plots import style  # noqa: E402
from plots.ntk_r_krr import setting  # noqa: E402
from post_processing import local_alpha, richardson_samples, sem_over_rows, trusted_range, window_centres  # noqa: E402

PLOTS = Path(__file__).resolve().parent / "GaussianAndCov"  # where save writes: a narrative's own folder
N_DEFAULT = NTK_SIZES[0]  # the sample size the figure shows
MS_DEFAULT = (1, 2, 3, 4, 40, "full")  # the Gaussians drawn by default
WIDTH, ASPECT = 7.06, 0.5  # the figure: two panels across a text block, and its height over its width
LW = plt.rcParams["lines.linewidth"]  # the events' line; the Gaussians thinner, the full Gaussian thinnest
FS_LABEL = 7  # the labels on the panels (the curves' names, the d lines)
LEADER = dict(color="#a0a0a0", lw=0.5)  # the line from a curve's end to its name
K_FIRST = 10  # the first window centre of a(k)

# One colour per set, the same in every figure: matplotlib's tab10, the Gaussians m = 5 to 10 a brown family.
COLOURS = {"events": "#1f77b4", "uniform": "#d62728", 1: "#bcbd22", 2: "#2ca02c", 3: "#17becf", 4: "#e377c2",
           5: "#d6a89f", 6: "#c88b7e", 7: "#ba6e5e", 8: "#a45646", 9: "#844539", 10: "#64352b",
           40: "#9467bd", "full": "#ff7f0e"}
PROCESS = {"Zqq": r"$Z \to q\bar q$"}  # the process field in words, for the labels
K_COV, N_UNDER, EPS = 100, 15, np.finfo(float).eps  # the covariance figure: modes shown, faint modes under the floor, the SVD's precision


def sets(base_key, ms=MS_DEFAULT, uniform=True):
    """The sets of the figure, in the key's order: a list of dicts with name (COLOURS' key), key, label (the coloured
    key's entry), short (the name on the panel), d (the Weyl law's dimension, None for the full Gaussian), lw."""
    assert base_key["gauss"] is None and base_key["process"] != "uniform", "the base key is an event type's"
    process = PROCESS.get(base_key["process"], base_key["process"])
    d_events = 3 * base_key["M"] - 7
    out = [dict(name="events", key=base_key, label=f"{process} events", short=f"{process} events", d=d_events, lw=LW)]
    if uniform:
        key = {**base_key, "process": "uniform"}
        out.append(dict(name="uniform", key=key, label="uniform events", short="uniform events", d=d_events, lw=LW))
    for m in ms:
        key = {**base_key, "gauss": m}
        if m == "full":
            out.append(dict(name=m, key=key, label="Gaussian, full covariance", short="full", d=None, lw=0.5 * LW))
        else:
            out.append(dict(name=m, key=key, label=rf"Gaussian, $m = {m}$", short=rf"$m = {m}$", d=m, lw=0.8 * LW))
    return out


def spectrum_data(key, N=N_DEFAULT):
    """What the figure draws for one set: a dict with k and lam (the mean Richardson spectrum, k = 1 .. k_tr, the
    spectrum's trusted range) and err (its SEM); ks (the window centres from K_FIRST to the local exponents' trusted
    range), a (the local exponent there) and u (its uncertainty, the larger of the SEM over the samples and the fit's
    error).

    Raises FileNotFoundError when the set's spectra are not saved.
    """
    lam_s = richardson_samples(key, N)
    trusted = trusted_range(key)
    k_tr = trusted["spectrum"]
    ks = window_centres(trusted["alpha"])
    ks = ks[ks >= K_FIRST]
    a, u_samples, u_fit = local_alpha(lam_s, ks)
    return dict(k=np.arange(1, k_tr + 1), lam=lam_s.mean(axis=0)[:k_tr], err=sem_over_rows(lam_s)[:k_tr],
                ks=ks, a=a, u=np.maximum(u_samples, u_fit))


def _key_legend(fig, drawn, y_top, ncol=4):
    """The coloured key under the title: the sets' names in reading order, ncol to a row, each handle a line over its
    band; returns the key's bottom in figure fraction."""
    nrow = -(-len(drawn) // ncol)
    order = [r * ncol + c for c in range(ncol) for r in range(nrow) if r * ncol + c < len(drawn)]  # row by row
    handles = [(Patch(color=COLOURS[drawn[i]["name"]], alpha=style.BAND_ALPHA, lw=0),
                Line2D([], [], color=COLOURS[drawn[i]["name"]], lw=drawn[i]["lw"])) for i in order]
    legend = fig.legend(handles, [drawn[i]["label"] for i in order], loc="upper center", bbox_to_anchor=(0.5, y_top),
                        ncol=ncol, frameon=False, handler_map={tuple: HandlerTuple(ndivide=1, pad=0)}, handlelength=2.6,
                        columnspacing=2.0)
    legend.set_in_layout(False)
    box = legend.get_window_extent(fig.canvas.get_renderer())
    return y_top - (box.height / fig.dpi + 3 / 72) / fig.get_figheight()


def _end_labels(ax, items, gap_pt):
    """Each curve's name right of its end, in its colour, stacked gap_pt apart where the ends are close, with a grey
    leader from the end: items are (x_end, y_end, text, colour). Returns the texts."""
    fig = ax.figure
    fig.canvas.draw()
    A = ax.get_window_extent(fig.canvas.get_renderer())
    items = sorted(items, key=lambda t: t[1])
    x_lab = max(x for x, *_ in items) * 1.25
    gap = gap_pt * fig.dpi / 72
    ys = [ax.transData.transform((x, y))[1] for x, y, _, _ in items]
    groups = [[y] for y in ys]  # ends closer than gap form a group, centred on their mean
    while True:
        pos = [[np.mean(g) + (i - (len(g) - 1) / 2) * gap for i in range(len(g))] for g in groups]
        for i in range(len(groups) - 1):
            if pos[i][-1] + gap > pos[i + 1][0] + 1e-9:
                groups[i:i + 2] = [groups[i] + groups[i + 1]]
                break
        else:
            break
    pos = [p for g in pos for p in g]
    for i in range(len(pos) - 1, -1, -1):  # inside the panel
        pos[i] = min(pos[i], A.y1 - gap / 2 if i == len(pos) - 1 else pos[i + 1] - gap)
    for i in range(len(pos)):
        pos[i] = max(pos[i], A.y0 + gap / 2 if i == 0 else pos[i - 1] + gap)
    inv = ax.transData.inverted()
    texts = []
    for (x, y, text, colour), yd in zip(items, pos):
        y_lab = inv.transform((A.x0, yd))[1]
        texts.append(ax.text(x_lab, y_lab, text, color=colour, fontsize=FS_LABEL, va="center", ha="left"))
        ax.plot([x * 1.03, x_lab / 1.04], [y, y_lab], zorder=1, **LEADER)
    return texts


def _fits(ax, texts, pad=2):
    """Whether every text lies inside the panel and clear of every curve's points."""
    fig = ax.figure
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    A = ax.get_window_extent(rend)
    for t in texts:
        b = t.get_window_extent(rend).padded(pad)
        if not (A.x0 <= b.x0 and b.x1 <= A.x1 and A.y0 <= b.y0 and b.y1 <= A.y1):
            return False
        for line in ax.lines:
            if line.get_gid() != "data":
                continue
            xy = ax.transData.transform(np.column_stack([line.get_xdata(), line.get_ydata()]))
            if np.any((xy[:, 0] > b.x0) & (xy[:, 0] < b.x1) & (xy[:, 1] > b.y0) & (xy[:, 1] < b.y1)):
                return False
    return True


def plot(base_key, ms=MS_DEFAULT, uniform=True, N=N_DEFAULT):
    """The figure: lambda_k (left) and a(k) (right) of the base key's events, their Gaussians of the m in ms and the
    uniform events (if uniform), at the sample size N, each up to its trusted range, with the setting and the
    coloured key above the panels.
    Output: the figure, and the list of the sets drawn (sets' dicts, with the data of spectrum_data under "data")."""
    drawn = []
    for s in sets(base_key, ms, uniform):
        try:
            drawn.append({**s, "data": spectrum_data(s["key"], N)})
        except FileNotFoundError as missing:
            print(f"{s['label']}: left out, no spectra yet ({missing.filename})")
    assert drawn, "no set has saved spectra"
    fig, (axl, axr) = style.figure(WIDTH, ASPECT, ncols=2)

    # the head: the setting, then the key; the panels are laid out below them
    y = 1 - 3 / 72 / fig.get_figheight()
    head = setting(base_key)  # two lines: the events, then M, the features, the network
    title = fig.suptitle(head, y=y, va="top", fontsize=8)
    title.set_in_layout(False)
    y -= (title.get_window_extent(fig.canvas.get_renderer()).height / fig.dpi + 2 / 72) / fig.get_figheight()
    fig.get_layout_engine().set(rect=(0, 0, 1, _key_legend(fig, drawn, y)))

    # left: lambda_k with its SEM band, up to the trusted range
    for s in drawn:
        c, x = COLOURS[s["name"]], s["data"]
        axl.plot(x["k"], x["lam"], color=c, lw=s["lw"], gid="data")
        axl.fill_between(x["k"], x["lam"] - x["err"], x["lam"] + x["err"], color=c, alpha=style.BAND_ALPHA, lw=0)
    axl.set_xscale("log")
    axl.set_yscale("log")
    axl.set_xlabel("mode $k$")
    axl.set_ylabel(r"$\lambda_k$")
    ends = [(s["data"]["k"][-1], s["data"]["lam"][-1], s["short"], COLOURS[s["name"]]) for s in drawn]
    x_end = max(e[0] for e in ends)
    for factor in (8, 10, 12, 16, 20, 25, 30, 40, 50, 60, 80):  # room for the names right of the curves
        axl.set_xlim(0.7, x_end * factor)
        for t in [t for t in axl.texts] + [ln for ln in axl.lines if ln.get_gid() != "data"]:
            t.remove()
        if _fits(axl, _end_labels(axl, ends, 1.15 * FS_LABEL)):
            break
    else:
        raise RuntimeError("the curves' names do not fit on the lambda_k panel")

    # right: d_eff(a(k)) = 1 / (a(k) - 1) with its band u / (a - 1)^2, up to the local exponents' trusted range; a
    # window with a(k) <= 1 has no d_eff (left blank)
    for s in drawn:
        c, x = COLOURS[s["name"]], s["data"]
        with np.errstate(divide="ignore", invalid="ignore"):
            d_eff = np.where(x["a"] > 1, 1 / (x["a"] - 1), np.nan)
            u = x["u"] / (x["a"] - 1) ** 2
        s["data"]["d_eff"], s["data"]["d_eff_u"] = d_eff, u
        axr.plot(x["ks"], d_eff, color=c, lw=s["lw"], gid="data")
        axr.fill_between(x["ks"], d_eff - u, d_eff + u, color=c, alpha=style.BAND_ALPHA, lw=0)
    axr.set_xscale("log")
    axr.set_xlabel("mode $k$")
    axr.set_ylabel(r"$d_{\rm eff}(a(k)) := 1/(a(k) - 1)$")
    lo = min(np.nanmin(s["data"]["d_eff"]) for s in drawn)
    hi = max(np.nanmax(s["data"]["d_eff"]) for s in drawn)
    hi = max([hi] + [s["d"] for s in drawn if s["d"] is not None and s["d"] < 1.5 * hi])  # a Weyl line just above fits in
    y_lo, y_hi = max(0, lo - 0.12 * (hi - lo)), hi + 0.12 * (hi - lo)
    axr.set_ylim(y_lo, y_hi)
    # the Weyl law's d_eff = d: one dashed line per d inside the panel, the events' d (shared by both kinds) in black
    weyl = {}
    for s in drawn:
        if s["d"] is not None and y_lo < s["d"] < y_hi:
            colour = "k" if s["d"] == 3 * base_key["M"] - 7 else COLOURS[s["name"]]
            text = rf"$d = {s['d']}$" + (rf" ($M = {base_key['M']}$)" if colour == "k" else "")
            weyl[s["d"]] = (colour, text)
    labels = []
    for d, (colour, text) in weyl.items():
        axr.axhline(d, color=colour, lw=0.8, ls=(0, (4, 3)), zorder=0.6)
        labels.append(axr.annotate(text, xy=(0.99, d), xycoords=axr.get_yaxis_transform(), xytext=(0, 1.5),
                                   textcoords="offset points", color=colour, va="bottom", ha="right", fontsize=FS_LABEL))
    k_first = min(s["data"]["ks"][0] for s in drawn)
    k_last = max(s["data"]["ks"][-1] for s in drawn)
    for factor in (2, 2.5, 3.2, 4, 5, 6.3, 8, 10):  # room for the d labels right of the curves; the widest if none fits
        axr.set_xlim(k_first / 1.2, k_last * factor)
        if _fits(axr, labels):
            break
    return fig, drawn


def plot_cov(base_key):
    """The covariance figure: the mean covariance spectrum of the base key's events (filled circles) and of the uniform
    events at its M (open squares) against k = 1 .. K_COV, with SEM error bars, the rounding floor and the faint
    eigenvalues under it. Output: the figure."""
    process = PROCESS.get(base_key["process"], base_key["process"])
    items = [dict(name="uniform", key={**base_key, "process": "uniform"}, label=rf"uniform events, $M = {base_key['M']}$",
                  marker="s", filled=False),  # drawn first: open squares would hide filled circles
             dict(name="events", key=base_key, label=rf"{process} events, $M = {base_key['M']}$", marker="o", filled=True)]
    for it in items:
        lam = load_cov_spectrum(it["key"])
        it["lam"], it["err"] = lam.mean(axis=0)[:K_COV], sem_over_rows(lam)[:K_COV]
    floor = EPS**2 * max(it["lam"][0] for it in items)
    fig, ax = style.figure()
    y = 1 - 3 / 72 / fig.get_figheight()
    norm = {"none": "standardized", "1": "normalized to 1", "sqrt_n0": r"normalized to $\sqrt{n_0}$"}[base_key["normalize"]]
    head = (rf"{process} at $\sqrt{{s}} = {base_key['ecm']}$ GeV, $\alpha_s = {base_key['alpha_s']}$ "
            + ("running" if base_key["alpha_s_running"] else "fixed") + ", " + ("massless" if base_key["massless"] else "massive")
            + f" quarks; {base_key['features']} {norm}\ncovariance of {COV_N:,} events, mean of {NTK_SAMPLES} samples")
    title = fig.suptitle(head, y=y, va="top", fontsize=8)
    title.set_in_layout(False)
    y -= (title.get_window_extent(fig.canvas.get_renderer()).height / fig.dpi + 2 / 72) / fig.get_figheight()
    fig.get_layout_engine().set(rect=(0, 0, 1, _key_legend(fig, [{**it, "lw": LW} for it in items[::-1]], y, ncol=2)))
    ax.axhline(floor, color="0.35", lw=0.8, ls="--", zorder=0.5)
    ax.text(1.5, floor * 2.5, "rounding floor", color="0.35", fontsize=8, ha="left", va="bottom")
    k = np.arange(1, K_COV + 1)
    ms, mew = 2.4, 0.6
    for it in items:
        c, ok = COLOURS[it["name"]], it["lam"] > floor
        under = ~ok & (k <= ok.sum() + N_UNDER)
        marks = dict(marker=it["marker"], mfc=c if it["filled"] else "white", mec=c)
        z = 4 if it["filled"] else 2
        ax.errorbar(k[ok], it["lam"][ok], yerr=it["err"][ok], color=c, lw=0.8, ms=ms, mew=mew, elinewidth=0.8, capsize=0,
                    zorder=z, **marks)
        if it["filled"]:
            ax.plot(k[under], it["lam"][under], "o", ms=1.2 * ms, color=c, alpha=0.25, mew=0, zorder=z)
        else:
            ax.plot(k[under], it["lam"][under], "s", ms=ms, mfc="white", mec=c, mew=mew, alpha=0.25, zorder=z)
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(FixedLocator(10.0 ** np.arange(-40, 11, 5)))  # a label every five decades
    ax.yaxis.set_minor_locator(FixedLocator(10.0 ** np.arange(-40, 11)))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(0, K_COV + 1)
    ax.set_xlabel("mode $k$")
    ax.set_ylabel(r"covariance eigenvalue $\lambda_k$")
    return fig


def folder(base_key):
    """Where save writes: plots/GaussianAndCov/<base event name>/M<M>_<features>_<kernel name>_L<depth>/."""
    return PLOTS / event_name(base_key) / f"M{base_key['M']}_{base_key['features']}_{kernel_name(base_key)}_L{base_key['depth']}"


def save(base_key, ms=MS_DEFAULT, uniform=True, N=N_DEFAULT):
    """Writes the figures of plot(...) and plot_cov(...) as spectrum_alpha and cov_spectrum (.pdf and .png) into
    folder(base_key); a figure whose files are missing is skipped and said so. Returns the paths written."""
    out = folder(base_key)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for name, draw in (("spectrum_alpha", lambda: plot(base_key, ms, uniform, N)[0]), ("cov_spectrum", lambda: plot_cov(base_key))):
        try:
            fig = draw()
        except (FileNotFoundError, AssertionError) as missing:
            print(f"{name}: skipped ({missing})")
            continue
        for suffix in (".pdf", ".png"):
            fig.savefig(out / (name + suffix))
            written.append(out / (name + suffix))
        plt.close(fig)
    return written


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    key_from_args(parser)
    parser.add_argument("--ms", nargs="+", type=lambda v: v if v == "full" else int(v), default=list(MS_DEFAULT),
                        metavar="m|full", help="the Gaussians drawn")
    parser.add_argument("--no-uniform", action="store_true", help="leave the uniform events out")
    parser.add_argument("--N", type=int, default=N_DEFAULT, help="the sample size shown")
    args = parser.parse_args()
    key = key_of(args)
    assert key["gauss"] is None, "give the events' key; --ms names the Gaussians"
    for path in save(key, tuple(args.ms), not args.no_uniform, args.N):
        print(path)
