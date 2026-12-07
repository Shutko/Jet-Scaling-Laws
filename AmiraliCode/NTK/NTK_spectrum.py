import ctypes
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import scipy.linalg


def standardizer(X_std):
    mean, sd = X_std.mean(axis=0), X_std.std(axis=0)
    assert (sd > 1e-12 * np.abs(mean)).all(), "constant column"
    return mean, sd


N_STD = 1_000_000
SIZES = (80_000, 10_000, 3_000, 1_000)
SAMPLES = 10


def rows(N, s):
    """Rows of sample s of size N in the feature file, and of its half-size sample: two slices.

    Rows 0, ..., N_STD - 1 are the standardization set. Then, for each N in SIZES and
    s = 0, ..., SAMPLES - 1 in that order: N rows (sample s of size N), then N/2 rows (its half).
    """
    before = sum(SAMPLES * (n + n // 2) for n in SIZES[: SIZES.index(N)])
    start = N_STD + before + s * (N + N // 2)
    return slice(start, start + N), slice(start + N, start + N + N // 2)


SW2, SB2 = 2.0, 0.1


def arccos_relu(Sigma12, Sigma11, Sigma22):
    """The two Gaussian averages of one ReLU layer, for every pair of events (x, x').

    Sigma12: (n, n') matrix Sigma(x, x'); Sigma11: (n,) Sigma(x, x); Sigma22: (n',) Sigma(x', x').
    cos theta = Sigma12 / sqrt(Sigma11 Sigma22). Returns, each (n, n'):
    relu_relu = <relu(u) relu(u')> = sqrt(Sigma11 Sigma22) (sin theta + (pi - theta) cos theta)/2pi
    step_step = <step(u) step(u')> = (pi - theta) / 2pi, the chance that u and u' are both positive,
    (u, u') a centred Gaussian pair with covariance Sigma; step = relu' (1 if u > 0, else 0).
    """
    norm = np.sqrt(np.outer(Sigma11, Sigma22))
    cos = np.clip(Sigma12 / norm, -1.0, 1.0)
    theta = np.arccos(cos)
    relu_relu = norm * (np.sqrt(1 - cos**2) + (np.pi - theta) * cos) / (2 * np.pi)
    step_step = (np.pi - theta) / (2 * np.pi)
    return relu_relu, step_step


def ntk(X1, X2, depth=4, sw2=SW2, sb2=SB2):
    """NTK matrix K(x, x') of a ReLU network with `depth` hidden layers; x: rows of X1, x': of X2.

    X1: (n, n0), X2: (n', n0), standardized events; n0 = X1.shape[1], the features per event (337).
    Start:      Sigma(x, x') = sw2 x.x' / n0 + sb2,  K = Sigma
    Each layer: Sigma(x, x') = sw2 relu_relu + sb2,  K = K sw2 step_step + Sigma
    On the diagonal theta = 0, so Sigma(x, x) becomes sw2 Sigma(x, x) / 2 + sb2.
    Returns K, (n, n').
    """
    n0 = X1.shape[1]
    Sigma12 = sw2 * (X1 @ X2.T) / n0 + sb2
    Sigma11 = sw2 * np.einsum("ij,ij->i", X1, X1) / n0 + sb2
    Sigma22 = sw2 * np.einsum("ij,ij->i", X2, X2) / n0 + sb2
    K = Sigma12.copy()
    for _ in range(depth):
        relu_relu, step_step = arccos_relu(Sigma12, Sigma11, Sigma22)
        Sigma12 = sw2 * relu_relu + sb2
        Sigma11, Sigma22 = sw2 * Sigma11 / 2 + sb2, sw2 * Sigma22 / 2 + sb2
        K = K * sw2 * step_step + Sigma12
    return K


def kernel_matrix(F, depth=4, threads=1, rows=100):
    """K_ij := K(x_i, x_j) / N over the N events of F (N, n0), standardized: shape (N, N).

    The 1/N makes (1/N) sum_j K(x_i, x_j) phi(x_j) the sample estimate of the integral of
    K(x_i, x') phi(x') over the event density, so the eigenvalues of K_ij estimate the lambda_k.
    Filled `rows` rows at a time: block(i) is rows i, ..., i + rows - 1 against all N events.
    `threads` blocks run at once (numpy releases Python's lock in its array work, so they run in
    parallel); each block writes its own rows of K, so the result does not depend on `threads`.
    """
    N = len(F)
    K = np.empty((N, N))

    def block(i):
        K[i : i + rows] = ntk(F[i : i + rows], F, depth) / N

    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(block, range(0, N, rows)))
    return K


def set_blas_threads(n):
    """Sets the threads of the math library (BLAS/LAPACK) to n; returns the number now set.

    On Rorqual numpy and scipy call it through FlexiBLAS; the copy numpy loaded is found in
    /proc/self/maps (Rorqual also offers another FlexiBLAS version, whose unloaded copy crashes
    when called). Returns None without FlexiBLAS (the PC: there OPENBLAS_NUM_THREADS sets it).
    """
    loaded = sorted({line.split()[-1] for line in open("/proc/self/maps") if "/libflexiblas.so" in line})
    if not loaded:
        return None
    lib = ctypes.CDLL(loaded[0])
    lib.flexiblas_set_num_threads(ctypes.c_int(n))
    return int(lib.flexiblas_get_num_threads())


def spectrum(F, depth=4, threads=1, driver="evd"):
    """lambda_k(N), the eigenvalues of K_ij = K(x_i, x_j) / N, largest first: shape (N,).

    Filling K: `threads` blocks at once, 1 BLAS thread each; eigh: `threads` BLAS threads.
    eigh(K.T, overwrite_a=True) lets LAPACK work in K's own memory: K is symmetric, so K.T is
    the same matrix in the memory layout LAPACK wants, and no second N x N copy is made (51 GB at
    N = 80,000). check_finite=False skips a scan for NaNs. driver "evd": the LAPACK method of our
    Rorqual runs. eigh returns increasing eigenvalues; [::-1] makes lam[0] = lambda_1.
    """
    set_blas_threads(1)
    K = kernel_matrix(F, depth, threads)
    set_blas_threads(threads)
    lam = scipy.linalg.eigh(
        K.T, eigvals_only=True, overwrite_a=True, check_finite=False, driver=driver
    )
    return lam[::-1]


def NTKsample_inputFeatures(path, N, s):
    """The inputs of NTK from sample s of size N and of its half, from the feature file at path: two arrays.

    Each column is shifted and scaled by its mean and standard deviation over the standardization
    rows. mmap_mode="r" reads from disk only the rows that are used.
    """
    F = np.load(path, mmap_mode="r")
    full, half = rows(N, s)
    assert half.stop <= len(F), f"{path} has {len(F)} rows, sample needs {half.stop}"
    mean, sd = standardizer(F[:N_STD])
    return (F[full] - mean) / sd, (F[half] - mean) / sd


def save_spectra(path, N, s, depth=4, threads=1):
    """lambda_k of sample s of size N and of its half, each saved as L<depth>_N<n>_s<s>.npy.

    The feature file data/features/<feature type>/<set>.npy at path gives the folder
    data/spectra/<feature type>/<set>/. A spectrum whose file exists is skipped.
    """
    assert N // 2 not in SIZES, f"the half's file (n = {N // 2}) would clash with the samples of size {N // 2}"
    path = Path(path)
    out_dir = path.parents[2] / "spectra" / path.parent.name / path.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    for X in NTKsample_inputFeatures(path, N, s):
        out = out_dir / f"L{depth}_N{len(X)}_s{s}.npy"
        if out.exists():
            print(out, "exists, skipped")
            continue
        np.save(out, spectrum(X, depth, threads))
        print(out)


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


if __name__ == "__main__":
    import argparse
    import os

    parser = argparse.ArgumentParser()
    parser.add_argument("--features", required=True)
    parser.add_argument("--N", type=int, nargs="+", required=True)
    parser.add_argument("--s", type=int, required=True)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    a = parser.parse_args()
    for N in a.N:
        save_spectra(a.features, N, a.s, a.depth, a.threads)
