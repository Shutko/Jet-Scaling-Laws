"""Everything for one event type, from its key (keys.py): events, features, targets, NTK spectra, tails, KRR draws.

run_all(key) runs the steps in order; each data step writes files into paths(key) and skips a file that exists (the
plots step rewrites its figures in plots/NTK-r-KRR), so a step can be run again, or alone (steps=("spectra",)). The
GPU modules (spectrum.py, krr_gpu.py) and Pythia are imported inside the steps that need them, so that a CPU job never
imports cupy and a GPU job never imports pythia8mc.

Command line (jobs/*.sbatch): python pipeline.py --steps spectra --process Zqq --ecm 91.188 --alpha-s 0.1365
--alpha-s-running --massive --M 3 --features efpV3D20 --target thrust --depth 4 --normalize none --sb2 0.1 [--workers 64]
[--part i n]; the spectra step makes the spectra and the tails
"""

import re
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from itertools import repeat

import numpy as np

from keys import (EVENTS_PER_SEED, KRR_DRAWS, KRR_N_TEST, KRR_TARGETS, NTK_SAMPLES, NTK_SIZES, STEPS, draw_slices,
                  key_from_args, key_of, layout, paths, sample_slices, save_atomic, seed_files, standardization,
                  standardized_rows)
from targets import TARGETS

if not __debug__:  # the numerical guards of the steps are asserts, which python -O would skip
    raise SystemExit("pipeline.py refuses to run under python -O: its checks are asserts")


def run_all(key, steps=STEPS, workers=1, part=(0, 1)):
    """Everything for the event type key: the steps in order, each skipping the files that exist.

    Inputs:
    key: the event type (keys.py).
    steps: which of "events", "features", "targets", "spectra" (spectra and tails), "krr", "plots" to run.
    workers: processes for the CPU steps (events, features, targets).
    part: (i, n): the features and targets steps do seed files i, i + n, i + 2n, ... only, and the spectra step the
        sample pairs i, i + n, ... of the list (N, s) over NTK_SIZES then NTK_SAMPLES (a job array's share).
    """
    if "events" in steps:
        make_events(key, layout()["end"], workers)
    if "features" in steps:
        make_features(key, workers, part)
    if "targets" in steps:
        make_targets(key, workers, part)
    if "spectra" in steps:
        pairs = [(N, s) for N in NTK_SIZES for s in range(NTK_SAMPLES)]
        for N, s in pairs[part[0] :: part[1]]:
            save_spectra(key, N, s)
    if "krr" in steps:
        for p_max, n_draws in KRR_DRAWS:
            save_krr_draws(key, p_max, n_draws)
    if "plots" in steps:
        from plots.ntk_r_krr import save_all  # imported here: matplotlib is needed only for this step

        save_all(key)


# Events, features, targets: one file per seed


def make_events(key, n_rows, workers=1):
    """Seed files 1, 2, ... of the key's events until they hold n_rows events of M particles: their paths, in order.

    Inputs:
    key: the event type; process, ecm, alpha_s, alpha_s_running and massless set the Pythia run (gen_Zqq.py).
    n_rows: the rows the row table needs (layout()["end"]).
    workers: seed files generated at once, one process each; the last batch may overshoot.

    Method: the gaps a killed job left in the seed numbers are filled first, then new seeds follow the last one.
    """
    folder = paths(key)["events"]
    folder.mkdir(parents=True, exist_ok=True)
    present = {int(p.stem[4:]) for p in folder.glob("seed*.npz")}
    missing = [s for s in range(1, max(present, default=0) + 1) if s not in present]  # the gaps a killed job left
    if missing:
        with ProcessPoolExecutor(workers) as pool:
            list(pool.map(generate_seed, repeat(key), missing))
    files = seed_files(folder, "npz")
    while events_at_M(files, key["M"]) < n_rows:
        batch = range(len(files) + 1, len(files) + 1 + workers)
        with ProcessPoolExecutor(workers) as pool:
            files += list(pool.map(generate_seed, repeat(key), batch))
    return files


def events_at_M(files, M):
    """The number of events with an M-particle snapshot in the seed files (the rows they give at M)."""
    return sum(len(np.load(f)[f"snap{M - 2}_event"]) for f in files)


def generate_seed(key, seed):
    """One seed file of EVENTS_PER_SEED Pythia events of the key's process, seed<seed>.npz: its path (skipped if it exists)."""
    import gen_Zqq  # imported here: it needs pythia8mc, which only the CPU environment has

    path = paths(key)["events"] / f"seed{seed}.npz"
    if not path.exists():
        settings = dict(ecm=key["ecm"], alpha_s=key["alpha_s"], alpha_s_order=int(key["alpha_s_running"]),
                        massless=key["massless"])
        finals, snaps, version = gen_Zqq.generate(EVENTS_PER_SEED, seed, **settings)
        save_atomic(gen_Zqq.save, path, finals, snaps, version, seed, **settings)
        print(path)
    return path


def feature_set(name):
    """V and D of the feature set efpV<V>D<D>: the EFPs of multigraphs with at most V vertices and D edges."""
    m = re.fullmatch(r"efpV(\d+)D(\d+)", name)
    assert m, f"feature set {name!r} is not efpV<V>D<D>"
    return int(m[1]), int(m[2])


def make_features(key, workers=1, part=(0, 1)):
    """The features of each seed file's M-particle snapshot, seed<k>.npy in paths(key)["features"], one row per event.

    Inputs:
    workers: seed files done at once, one process each.
    part: (i, n): only the seed files i, i + n, ... (counting from 0), for a job array.
    """
    files = seed_files(paths(key)["events"], "npz")[part[0] :: part[1]]
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(features_of_seed, repeat(key), files))


def features_of_seed(key, event_file):
    """The features of one seed file's M-particle snapshot (EFP_Vvertex_features_generation.efps_chunked), saved. With
    massless quarks the EFPs of graphs that cannot be M-coloured vanish identically and are dropped (drop_noncolourable);
    with masses they are kept."""
    from EFP_Vvertex_features_generation import efps_chunked

    out = paths(key)["features"] / f"{event_file.stem}.npy"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        V, D = feature_set(key["features"])
        save_atomic(np.save, out, efps_chunked(np.load(event_file)[f"snap{key['M'] - 2}_p"], V, D, drop_noncolourable=key["massless"]))
        print(out)


def make_targets(key, workers=1, part=(0, 1)):
    """The labelled target of each seed file's M-particle snapshot, seed<k>.npy in paths(key)["targets"], aligned with
    the feature rows. Inputs as make_features."""
    files = seed_files(paths(key)["events"], "npz")[part[0] :: part[1]]
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(target_of_seed, repeat(key), files))


def target_of_seed(key, event_file):
    """The key's target (TARGETS in targets.py) of one seed file's M-particle snapshot, saved."""
    out = paths(key)["targets"] / f"{event_file.stem}.npy"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        save_atomic(np.save, out, TARGETS[key["target"]](np.load(event_file)[f"snap{key['M'] - 2}_p"]))
        print(out)


# NTK spectra and tails, per sample


def sample_name(key, n, s):
    """The file name of sample s with n events: L<depth>_N<n>_s<s>.npy, in paths(key)["spectra"] and under each target in
    paths(key)["tails"]."""
    return f"L{key['depth']}_N{n}_s{s}.npy"


def save_spectra(key, N, s):
    """The spectrum and both targets' tails of NTK sample s of size N and of its half, one dense eigensolve each.

    Output: for the sample (n = N) and its half (n = N/2), L<depth>_N<n>_s<s>.npy (sample_name) in
    paths(key)["spectra"], all n eigenvalues of K / n largest first (spectrum.all_eigenvalues), and in
    paths(key)["tails"] / <target> for the labelled target and K-random, T(1), ..., T(n) (spectrum.tail_sum). A matrix
    (the sample or its half) whose spectrum file and both tail files exist is skipped.

    Method: one reduction per matrix (spectrum.reduce_gpu); the eigenvalues from it (all_eigenvalues); the labelled
    target's powers from Q^T y (qt_vector_gpu, then the reflectors are freed) and T's eigenvectors (target_powers);
    K-random's powers are the eigenvalues. Two identities are checked on the way: the eigenvalues sum to the mean of
    K(x, x) (the trace), and |Q^T y| = |y|.
    Stops: if a half's size is itself a sample size (its file name would clash), or if an identity fails.
    """
    import cupy as cp
    from ntk_gpu import EPS, ntk_diag
    from spectrum import all_eigenvalues, qt_vector_gpu, reduce_gpu, target_powers, tail_sum

    assert N // 2 not in NTK_SIZES, "a half's size equals a sample size: the files would clash"
    p, (mean, sd, y_mean) = paths(key), standardization(key)
    for rows in sample_slices(N, s):
        n = rows.stop - rows.start
        name = sample_name(key, n, s)
        outputs = [p["spectra"] / name] + [p["tails"] / t / name for t in (key["target"], "K-random")]
        if all(f.exists() for f in outputs):  # the spectrum and both tails
            print(p["spectra"] / name, "and its tails exist, skipped")
            continue
        X, y = standardized_rows(key, rows, mean, sd, y_mean)  # y is centred already
        t = time.perf_counter()
        trace = float(ntk_diag(cp.asarray(X), key["depth"], sb2=key["sb2"]).mean())  # mean K(x, x) = sum of the eigenvalues of K / n
        d, e, K, tau = reduce_gpu(X, key["depth"], key["sb2"])
        del X
        lam = all_eigenvalues(d, e) / n
        assert abs(lam.sum() - trace) <= 10 * n * EPS * trace, "the eigenvalues do not sum to the trace"
        q = qt_vector_gpu(K, tau, y)
        del K, tau
        cp.get_default_memory_pool().free_all_blocks()
        assert abs(np.linalg.norm(q) - np.linalg.norm(y)) <= 10 * n * EPS * np.linalg.norm(y), "Q^T y changed the norm of y"
        tails = {key["target"]: tail_sum(target_powers(d, e, q)), "K-random": tail_sum(lam)}
        assert abs(tails[key["target"]][0] - y @ y / n) <= 10 * n * EPS * (y @ y / n), "the powers do not sum to |y|^2 / n"
        for target, T in tails.items():
            (p["tails"] / target).mkdir(parents=True, exist_ok=True)
            save_atomic(np.save, p["tails"] / target / name, T)
        p["spectra"].mkdir(parents=True, exist_ok=True)
        save_atomic(np.save, p["spectra"] / name, lam)
        print(p["spectra"] / name, f"and the tails, {time.perf_counter() - t:.0f} s")


# KRR draws


def draws(key, p_max, n_draws, mean, sd, y_mean):
    """The draws of the KRR set with p_max, one after the other (a generator): (X_train, y_train, X_test, y_test), each
    draw's p_max training and KRR_N_TEST test rows (draw_slices), standardized and centred."""
    for k in range(n_draws):
        train, test = draw_slices(p_max, k)
        X_train, y_train = standardized_rows(key, train, mean, sd, y_mean)
        X_test, y_test = standardized_rows(key, test, mean, sd, y_mean)
        yield X_train, y_train, X_test, y_test


def read_ahead(items):
    """The items of an iterator, each taken from it while the caller works on the one before (a generator).

    Method: a second thread takes the next item while the caller works on the current one; here it reads and
    standardizes the next draw (numpy, which releases Python's lock) while krr_gpu works on the GPU.
    """
    end = object()  # what next returns once items is used up (no item can be this object)
    # a pool of one worker thread: pool.submit(f, *args) starts f(*args) there and returns a "future", whose
    # .result() waits for f's return value
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(next, items, end)
        while (item := future.result()) is not end:  # item := ...: assigns and tests in one step
            future = pool.submit(next, items, end)  # the next item, taken while the caller works on this one
            yield item


def save_krr_draws(key, p_max, n_draws):
    """The losses of the n_draws KRR draws with p_max training and KRR_N_TEST test events each, on the GPU.

    Output: L<depth>_P<p_max>_NT<n_test>_gpu.npz in paths(key)["krr"], holding P_array (the checkpoints P'),
    L_<target> for each target in KRR_TARGETS (shape (n_draws, len(P_array)): row k is draw k's loss at each P'),
    seconds (each draw's time in krr_gpu), p_max, n_test, n_draws, depth, sb2 and normalize. Skipped if it exists.

    Method: krr_gpu on each draw in turn, while the next draw's events are read and standardized (read_ahead).
    """
    from krr_gpu import krr_gpu  # imported here: cupy

    out = paths(key)["krr"] / f"L{key['depth']}_P{p_max}_NT{KRR_N_TEST}_gpu.npz"
    if out.exists():
        with np.load(out) as f:  # the file's draw count must be the one KRR_DRAWS asks for
            assert int(f["n_draws"]) == n_draws, f"{out} holds {int(f['n_draws'])} draws; KRR_DRAWS asks for {n_draws}"
        print(out, "exists, skipped")
        return
    assert n_draws > 0, n_draws
    mean, sd, y_mean = standardization(key)
    L = {target: [] for target in KRR_TARGETS}  # each draw's loss (not the Cholesky factor), one list per target
    seconds = []
    for X_train, y_train, X_test, y_test in read_ahead(draws(key, p_max, n_draws, mean, sd, y_mean)):
        t = time.perf_counter()
        res = krr_gpu(X_train, y_train, X_test, y_test, key["depth"], key["sb2"], KRR_TARGETS)
        seconds.append(time.perf_counter() - t)
        for target in L:
            L[target].append(res["L_" + target])
    out.parent.mkdir(parents=True, exist_ok=True)
    save_atomic(np.savez, out, P_array=res["P_array"], seconds=np.array(seconds), p_max=p_max, n_test=KRR_N_TEST, n_draws=n_draws,
             depth=key["depth"], sb2=key["sb2"], normalize=key["normalize"],
             **{"L_" + t: np.array(v) for t, v in L.items()})
    print(out, f"{n_draws} draws, {sum(seconds) / 60:.1f} min in krr_gpu")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", nargs="+", default=STEPS, choices=STEPS)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--part", type=int, nargs=2, default=(0, 1), metavar=("I", "N"))
    key_from_args(parser)
    a = parser.parse_args()
    run_all(key_of(a), a.steps, a.workers, tuple(a.part))
