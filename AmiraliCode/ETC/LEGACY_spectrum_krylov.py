"""LEGACY (2026-12-12): the block-Krylov top-N/30 spectrum, the CPU full spectrum and the tails from eigenvectors, as
they ran until the dense GPU eigensolver (spectrum.py) replaced them. A record: nothing live imports this file, and its
imports point at its own definitions where the live modules no longer have them.

The old spectrum.py's docstring:
The NTK spectrum of a sample of events: the top eigenpairs on the GPU, the full spectrum on the CPU, and the tails.

For n standardized events x_1, ..., x_n (keys.py), the spectrum is the eigenvalues lambda_1 >= ... >= lambda_n of
K_ij = K(x_i, x_j) / n (K the NTK, ntk_gpu.py), with unit eigenvectors u_1, ..., u_n. The 1/n makes
(1/n) sum_j K(x_i, x_j) phi(x_j) the sample estimate of the integral of K(x_i, x') phi(x') over the event density,
so the lambda_k estimate the kernel's eigenvalues. A spectrum of n events is trusted for k <= trusted_k(n) = n/30.

A target f (a labelled target such as thrust, or the K-random target, keys.py) has power p_k = (u_k . f)^2 / n in
mode k and tail T(k) = sum_{j >= k} p_j; for the K-random target p_k = lambda_k exactly (averaged over its draws), so
its tail needs no eigenvectors.
"""

import cupy as cp
import numpy as np
import scipy.linalg

from keys import NTK_SAMPLES, paths, sample_slices, standardization, standardized_rows
from spectrum import trusted_k


# ntk_gpu.py's panels_matvec_gpu (used by top_eigs_gpu only)

def panels_matvec_gpu(K_panels, V):
    """The product K V from K's panels (kernel_panels_gpu), on the GPU: a float64 cupy array (P, s).

    Inputs:
    K_panels: the panels of a symmetric P x P matrix K.
    V: s vectors of length P, as columns: a float64 cupy array (P, s).

    Method: each panel adds two products to K V: the entries it stores times V's rows of its columns, and their mirror
    images in K's upper triangle, which no panel stores: the panel's part below its top square, transposed.
    """
    P = len(V)
    KV = cp.zeros_like(V)
    for K_panel in K_panels:
        k0 = P - len(K_panel)  # the panel's first column (and row): it holds the rows k0, ..., P - 1
        b = K_panel.shape[1]  # its columns: K's columns k0, ..., k0 + b - 1
        KV[k0:] += K_panel @ V[k0 : k0 + b]  # the stored entries K[i, j], i >= k0, j in the panel's columns
        # K[i, j] for i in the panel's columns and j > k0 + b - 1 (right of the top square, in the upper triangle)
        # equals K[j, i], the panel's part below its top square: that part transposed, times V's rows k0 + b, ...
        KV[k0 : k0 + b] += K_panel[b:].T @ V[k0 + b :]
    return KV


# spectrum.py's Krylov route, the CPU full spectrum and the tails from eigenvectors

def spectrum_gpu(F, m, depth=4, sb2=0.1):
    """The m largest eigenvalues of K_ij = K(x_i, x_j) / n over the n events of F, and their unit eigenvectors, on the GPU.

    Inputs:
    F: the n events, standardized, one per row: a numpy or cupy array (n, n0); copied to the GPU as float64.
    m: the number of eigenpairs (trusted_k(n) for a sample).
    depth, sb2: the number of hidden layers and the bias variance (ntk_gpu; sb2's default is ntk_gpu.SB2).

    Output:
    lam: a numpy array (m,), lambda_1 >= ... >= lambda_m, eigenvalues of K / n.
    U: a numpy array (n, m), column k the unit eigenvector of lam[k] (sign arbitrary).

    Method: top_eigs_gpu on the panels of K itself; K and K / n have the same eigenvectors, so the eigenvalues are
    divided by n at the end.
    """
    import cupy as cp
    from ntk_gpu import kernel_panels_gpu  # noqa: E402

    K_panels = kernel_panels_gpu(cp.asarray(F, dtype=np.float64), depth, sb2)
    lam, U = top_eigs_gpu(K_panels, m)
    return lam / len(F), U


def spectrum_full(F, depth=4, sb2=0.1):
    """All n eigenvalues of K_ij = K(x_i, x_j) / n over the n events of F, largest first: a numpy array (n,).

    Inputs:
    F: the n events, standardized, one per row: a numpy or cupy array (n, n0).
    depth, sb2: as in spectrum_gpu.

    Method: K is built on the GPU in panels (kernel_panels_gpu), assembled in full in CPU memory (8 n^2 bytes: 80 GB
    at n = 1e5), and diagonalized by LAPACK's "evd" through scipy; the GPU holds no full diagonalization of this size.
    """
    import cupy as cp
    from ntk_gpu import kernel_panels_gpu  # noqa: E402

    K_panels = kernel_panels_gpu(cp.asarray(F, dtype=np.float64), depth, sb2)
    n = len(F)
    K = np.empty((n, n))
    for K_panel in K_panels:
        k0, b = n - len(K_panel), K_panel.shape[1]  # the panel's first column and its number of columns
        K[k0:, k0 : k0 + b] = cp.asnumpy(K_panel)  # the stored entries, rows k0, ..., n - 1
        K[k0 : k0 + b, k0 + b :] = K[k0 + b :, k0 : k0 + b].T  # their mirror images right of the top square
    K /= n
    # eigh works in K's own memory (overwrite_a) and skips the scan for NaNs; it returns increasing eigenvalues
    lam = scipy.linalg.eigh(K, eigvals_only=True, overwrite_a=True, check_finite=False, driver="evd")
    return lam[::-1]


def top_eigs_gpu(K_panels, m, tol=1e-13, seed=0, max_columns=None, check_columns=512):
    """The m largest eigenvalues of a symmetric positive semi-definite P x P matrix K and their unit eigenvectors, on the
    GPU, by block Krylov.

    Inputs:
    K_panels: K's lower triangle as panels (kernel_panels_gpu).
    m: the number of eigenpairs.
    tol: when to stop: once every residual |K u_k - lambda_k u_k| is at most tol lambda_1. Each lambda_k is then
        within tol lambda_1 of an eigenvalue of K; u_k is less accurate where eigenvalues nearly touch.
    seed: the seed of the random start vectors (another seed: the same results within tol, eigenvectors up to sign).
    max_columns: the largest basis allowed; the method stops with an error if the residuals are still above tol there.
        Default max(6 m, 30 b), b the block size, at most P.
    check_columns: how many residuals are computed at once; sets memory, not results.

    Output:
    lam: a numpy array (m,), lambda_1 >= ... >= lambda_m, the eigenvalues of K itself.
    U: a numpy array (P, m), column k the unit eigenvector of lam[k] (sign arbitrary).

    Method: an orthonormal basis Q of the span of V, K V, K^2 V, ... (V: b random vectors) is grown b columns at a
    time, and K is diagonalized inside that span (H = Q^T K Q, the Rayleigh-Ritz method); repeated multiplication by K
    grows the large-eigenvalue directions fastest, so the top m eigenpairs converge once the basis is a few times m.
    """
    import cupy as cp

    P = len(K_panels[0])  # panel 0 holds all the rows of K
    b = min(256, max(16, m // 10 // 16 * 16))  # the block size: about m / 10, a multiple of 16, from 16 to 256
    d_max = min(P, max_columns or max(6 * m, 30 * b))
    # The basis Q, filled b columns at a time, and H = Q^T K Q on the filled part. order="F" (column after column in
    # memory) makes the filled part Q[:, :d] one contiguous block, so products with it need no copy.
    Q = cp.empty((P, d_max), order="F")
    H = cp.empty((d_max, d_max))
    V, _ = cp.linalg.qr(cp.asarray(np.random.default_rng(seed).standard_normal((P, b))))  # b orthonormal columns
    # d: the number of basis columns filled; d_check: the basis size at which the residuals are next checked. A check
    # multiplies K by all m vectors, as much work as m more basis columns, so checks are spaced out: at 3 m, 3.5 m, ...
    d, d_check = 0, 3 * m
    while True:
        W = panels_matvec_gpu(K_panels, V)  # K times the newest block
        Q[:, d : d + b] = V
        H[: d + b, d : d + b] = Q[:, : d + b].T @ W  # H's new columns: Q^T K V
        H[d : d + b, :d] = H[:d, d : d + b].T  # and its new rows, by symmetry
        d += b
        if d >= d_check or d + b > d_max:
            # Rayleigh-Ritz: the eigenpairs of H (cupy's eigh gives them in increasing order); the eigenvectors s of
            # H for the top m theta, turned into vectors of length P by u = Q s
            theta, S = cp.linalg.eigh(H[:d, :d])
            lam, U = theta[::-1][:m], Q[:, :d] @ S[:, ::-1][:, :m]
            # each residual |K u_k - lam_k u_k|, check_columns at a time; the norms on the host (cupy's reductions
            # can fail to compile with our CUDA 12.6)
            res = np.concatenate([
                np.linalg.norm(cp.asnumpy(panels_matvec_gpu(K_panels, U[:, c : c + check_columns])
                                          - U[:, c : c + check_columns] * lam[c : c + check_columns]), axis=0)
                for c in range(0, m, check_columns)])
            if res.max() <= tol * float(lam[0]):
                return cp.asnumpy(lam), cp.asnumpy(U)
            d_check += m // 2
        assert d + b <= d_max, f"no convergence with {d} basis columns (max_columns = {d_max})"
        # The next block: K V made orthogonal to all d basis columns, then orthonormal (QR). Done twice: when much of
        # K V already lies in the span of Q, what one pass leaves is small, and that pass's rounding errors along Q
        # (about 1e-16 |K V|) are not small next to it. QR scales the leftover up to unit length, and the errors with
        # it, into real overlaps with Q. The second pass removes them.
        for _ in range(2):
            W -= Q[:, :d] @ (Q[:, :d].T @ W)
        V, _ = cp.linalg.qr(W)


def target_power(U, y, y_mean=0.0):
    """p_k = (u_k . (y - y_mean))^2 / n, the target's power in each mode k of U: a numpy array (U.shape[1],).

    Inputs:
    U: the unit eigenvectors u_k as columns, (n, m), largest lambda_k first.
    y: the target's values on the same n events, (n,).
    y_mean: the target's mean over the standardization rows (keys.py), so that y - y_mean is centred.

    Method: phi_k(x_i) = sqrt(n) u_ik has mean square 1 over the events, so u_k . y / sqrt(n) estimates the integral
    of phi_k f, and p_k is its square; with all n eigenvectors, sum_k p_k = mean((y - y_mean)^2).
    """
    return (U.T @ (y - y_mean)) ** 2 / len(y)


def tail_from_head(p, total):
    """T(k) = total - sum_{j < k} p_j for k = 1, ..., len(p): the tail from the head p_1, ..., p_m and the total sum.

    Inputs:
    p: the powers p_1, ..., p_m of the top m modes (target_power, or the eigenvalues for the K-random target).
    total: sum of all n powers: mean((y - y_mean)^2) for a labelled target, the trace mean(K(x, x)) for K-random.

    Method: the n modes are an orthonormal basis, so the tail is the total minus the head, and the head needs only
    the top modes; T(m) is small next to total, so rounding costs it about 1e-16 total in absolute terms.
    """
    return total - np.concatenate([[0.0], np.cumsum(p)[:-1]])


# pipeline.py's steps on these: the _onlyTop_gpu and _full_cpu files and tails/<target>/..._onlyTop_gpu.npy

def sample_name(key, n, s, suffix="onlyTop_gpu"):
    """The file name of sample s with n events: L<depth>_N<n>_s<s>_<suffix>.npy; onlyTop_gpu: the top trusted_k(N)
    eigenpairs by the GPU (and what is made from them); full_cpu: all eigenvalues, by the CPU's eigh."""
    return f"L{key['depth']}_N{n}_s{s}_{suffix}.npy"


def save_spectra(key, N, s):
    """The top trusted_k(N) eigenvalues and eigenvectors of NTK sample s of size N and of its half, on the GPU.

    Output: for the sample (n = N) and its half (n = N/2), L<depth>_N<n>_s<s>_onlyTop_gpu.npy in paths(key)["spectra"] (the
    eigenvalues, (m,)) and in paths(key)["eigvecs"] (their unit eigenvectors, (n, m)); both of a pair must be missing
    for the pair to be computed. The half gets the same m as the sample, so the two combine up to k = m.
    """

    p, mean, sd = paths(key), *standardization(key)[:2]
    assert N // 2 not in NTK_SIZES, f"the half's file (n = {N // 2}) would clash with the samples of size {N // 2}"
    for rows in sample_slices(N, s):
        name = sample_name(key, rows.stop - rows.start, s)
        if (p["spectra"] / name).exists() and (p["eigvecs"] / name).exists():
            print(p["spectra"] / name, "and its eigenvectors exist, skipped")
            continue
        X, _ = standardized_rows(key, rows, mean, sd, 0.0)
        lam, U = spectrum_gpu(X, trusted_k(N), key["depth"], key["sb2"])
        for folder, array in ((p["spectra"], lam), (p["eigvecs"], U)):
            folder.mkdir(parents=True, exist_ok=True)
            np.save(folder / name, array)
        print(p["spectra"] / name, p["eigvecs"] / name)


def save_spectrum_full(key, N, s):
    """All n eigenvalues of NTK sample s of size N and of its half (spectrum_full): L<depth>_N<n>_s<s>_full_cpu.npy in
    paths(key)["spectra"]. Needs a GPU and CPU memory for the full matrix (8 n^2 bytes)."""

    p, mean, sd = paths(key), *standardization(key)[:2]
    for rows in sample_slices(N, s):
        out = p["spectra"] / sample_name(key, rows.stop - rows.start, s, "full_cpu")
        if out.exists():
            print(out, "exists, skipped")
            continue
        X, _ = standardized_rows(key, rows, mean, sd, 0.0)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.save(out, spectrum_full(X, key["depth"], key["sb2"]))
        print(out)


def save_random_tails(key, N, s):
    """The K-random target's tail T(k) = sum_{j >= k} lambda_j, k = 1, ..., m, on NTK sample s of size N and on its half,
    from the GPU spectra: L<depth>_N<n>_s<s>_onlyTop_gpu.npy in paths(key)["tails"] / "K-random".

    Method: the n eigenvalues sum to the trace of K / n, the mean of K(x, x) over the events (ntk_diag), so
    T(k) = trace - sum_{j < k} lambda_j (tail_from_head); the GPU spectra hold the top m eigenvalues only.
    """
    from ntk_gpu import ntk_diag

    p, mean, sd = paths(key), *standardization(key)[:2]
    out_dir = p["tails"] / "K-random"
    out_dir.mkdir(parents=True, exist_ok=True)
    for rows in sample_slices(N, s):
        name = sample_name(key, rows.stop - rows.start, s)
        if (out_dir / name).exists():
            print(out_dir / name, "exists, skipped")
            continue
        X, _ = standardized_rows(key, rows, mean, sd, 0.0)
        np.save(out_dir / name, tail_from_head(np.load(p["spectra"] / name), ntk_diag(X, key["depth"], sb2=key["sb2"]).mean()))
        print(out_dir / name)


def save_tails(key, N, s):
    """The labelled target's tail T(k) = sum_{j >= k} p_j, k = 1, ..., m, on NTK sample s of size N and on its half,
    from the GPU eigenvectors: L<depth>_N<n>_s<s>_onlyTop_gpu.npy in paths(key)["tails"] / <target>.

    Method: p_j = (u_j . (y - y_mean))^2 / n (target_power); the n modes' powers sum to mean((y - y_mean)^2), so
    T(k) = that total - sum_{j < k} p_j (tail_from_head).
    """

    p, (mean, sd, y_mean) = paths(key), standardization(key)
    out_dir = p["tails"] / key["target"]
    out_dir.mkdir(parents=True, exist_ok=True)
    for rows in sample_slices(N, s):
        name = sample_name(key, rows.stop - rows.start, s)
        if (out_dir / name).exists():
            print(out_dir / name, "exists, skipped")
            continue
        _, y = standardized_rows(key, rows, mean, sd, y_mean)  # y is centred already
        np.save(out_dir / name, tail_from_head(target_power(np.load(p["eigvecs"] / name), y), np.mean(y**2)))
        print(out_dir / name)
