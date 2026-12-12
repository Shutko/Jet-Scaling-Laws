"""All n eigenvalues of the NTK matrix of n events, and the powers p_j of a target in all n modes, on one H100.

Route: K is built in full on the GPU (ntk_gpu.kernel_full_gpu, 8 n^2 bytes: 80 GB at n = 1e5), reduced in place to a
tridiagonal T = Q^T K Q by Householder reflections (cuSOLVER sytrd, sytrd_gpu; the reflections that make up Q stay in
K's memory), and T's eigenvalues come from LAPACK's sterf on the CPU (all_eigenvalues). They are the eigenvalues of
K, exactly, to the float64 rounding of K itself. For a labelled target the powers p_j = (u_j . y)^2 / n need the
eigenvectors u_j = Q z_j of K, z_j those of T; u_j . y = z_j . (Q^T y), so Q^T y is formed once on the GPU
(qt_vector_gpu) and the z_j come from LAPACK's stemr on the CPU (target_powers), never the n x n matrix U. For the
K-random target p_j = lambda_j. A spectrum of N events is trusted as an estimate of the N -> infinity spectrum for
k <= trusted_k(N) = N / 30 (Amir, 2026-12-07); the files hold all n eigenvalues.

cupy and the cuSOLVER call are inside the GPU functions, so that post_processing.py (CPU) can import this file.
"""

import ctypes

import numpy as np

TRUST = 1 / 30
_LOWER = 0  # CUBLAS_FILL_MODE_LOWER: the lower triangle of K is the one sytrd reads
CANARY = -1.2345678912345e301  # fills the guard after sytrd's workspace; the guard must be unchanged afterwards
GUARD = 40_000_000  # doubles of guard (320 MB)


def trusted_k(N):
    """The number of modes a spectrum of N events is trusted for: int(N / 30) (Amir, 2026-12-07)."""
    return int(N * TRUST)


# The spectrum


def spectrum_gpu(F, depth=4, sb2=0.1):
    """All n eigenvalues of K_ij = K(x_i, x_j) / n over the n events of F, largest first: a numpy array (n,).

    Inputs:
    F: the n events, standardized, one per row: a numpy or cupy array (n, n0); copied to the GPU as float64.
    depth, sb2: the number of hidden layers and the bias variance (ntk_gpu; sb2's default is ntk_gpu.SB2).

    Method: reduce_gpu, then all_eigenvalues, divided by n. The GPU memory (8 n^2 bytes) is freed on return.
    """
    import cupy as cp

    d, e, K, _ = reduce_gpu(F, depth, sb2)
    del K
    cp.get_default_memory_pool().free_all_blocks()
    return all_eigenvalues(d, e) / len(F)


def reduce_gpu(F, depth=4, sb2=0.1):
    """The tridiagonal form of the NTK matrix of the n events F: ntk_gpu.kernel_full_gpu, then sytrd_gpu.

    Inputs:
    F, depth, sb2: as in spectrum_gpu.

    Output:
    d, e: T's diagonal and off-diagonal (sytrd_gpu).
    reflectors, tau: Q's reflectors (the n x n cupy array that held K) and their scale factors (sytrd_gpu).
    """
    import cupy as cp
    from ntk_gpu import kernel_full_gpu

    K = kernel_full_gpu(cp.asarray(F, dtype=np.float64), depth, sb2)
    d, e, tau = sytrd_gpu(K)
    return d, e, K, tau


def all_eigenvalues(d, e):
    """All n eigenvalues of the tridiagonal T with diagonal d (n,) and off-diagonal e (n - 1,), largest first: a numpy
    array (n,), by LAPACK's dsterf (the QR iteration for eigenvalues only, through scipy). Stops if it does not converge."""
    from scipy.linalg import lapack

    w, info = lapack.dsterf(d, e)
    if info != 0:
        raise RuntimeError(f"dsterf info = {info}")
    return w[::-1]


# The Householder reduction K = Q T Q^T (cuSOLVER sytrd, through ctypes: cupy does not wrap it)


def _cusolver():
    """cupy's cuSOLVER handle and the libcusolver that cupy loaded (its path from /proc/self/maps), as a ctypes
    library with sytrd's two entry points declared."""
    import cupy as cp

    handle = cp.cuda.device.get_cusolver_handle()
    with open("/proc/self/maps") as maps:
        path = next(line.split()[-1] for line in maps if "libcusolver.so" in line)
    lib = ctypes.CDLL(path)
    P, I = ctypes.c_void_p, ctypes.c_int
    lib.cusolverDnDsytrd_bufferSize.argtypes = [P, I, I, P, I, P, P, P, P]
    lib.cusolverDnDsytrd.argtypes = [P, I, I, P, I, P, P, P, P, I, P]
    return handle, lib


def _raise_unless_ok(status, info=None):
    """Stops on a cuSOLVER error: a non-zero return status, or a non-zero info written by the routine."""
    import cupy as cp

    cp.cuda.Device().synchronize()
    if status != 0:
        raise RuntimeError(f"cuSOLVER status {status}")
    if info is not None and int(info.get()[0]) != 0:
        raise RuntimeError(f"cuSOLVER info {int(info.get()[0])}")


def sytrd_workspace(n):
    """The doubles cuSOLVER's Dsytrd writes in its workspace at size n: n^2/32 + 258 n (measured on CUDA 12.6 at
    n = 4e4 to 7e4; it asks for twice the quadratic term, 5.2 GB at n = 1e5, which does not fit beside K on one H100)."""
    return n * n // 32 + 258 * n


def sytrd_gpu(K):
    """K = Q T Q^T, T tridiagonal and Q orthogonal, by Householder reflections in K's own memory (cuSOLVER Dsytrd).

    Inputs:
    K: the n x n float64 cupy array of kernel_full_gpu (Fortran order; only the lower triangle is read).

    Output:
    d (n,), e (n - 1,): T's diagonal and off-diagonal, numpy arrays.
    tau (n - 1,): the reflectors' scale factors, a cupy array. K's lower triangle now holds the reflectors that
        make up Q (the input of the tails' Q^T y); K itself is gone.

    Method: Dsytrd asks for a workspace of n^2/16 + 258 n doubles, which at n = 1e5 does not fit beside K on one
    H100; measured, it writes only half of that (sytrd_workspace). So it is handed 1.15 times the measured amount plus
    1e6 doubles, followed by GUARD doubles of CANARY; the guard is checked afterwards and an error raised if any
    changed (a cuSOLVER that writes more; the fallback is then a second GPU for the workspace, TODO.md).
    Stops: on a cuSOLVER error or a changed guard.
    """
    import cupy as cp

    assert K.flags.f_contiguous and K.shape[0] == K.shape[1], "K must be square and in Fortran order"
    n = K.shape[0]
    handle, lib = _cusolver()
    d, e, tau, info = cp.empty(n), cp.empty(n - 1), cp.empty(n - 1), cp.zeros(1, dtype=cp.int32)
    lwork = ctypes.c_int()
    _raise_unless_ok(lib.cusolverDnDsytrd_bufferSize(handle, _LOWER, n, K.data.ptr, n, d.data.ptr, e.data.ptr,
                                                     tau.data.ptr, ctypes.byref(lwork)))
    lwork = min(lwork.value, int(1.15 * sytrd_workspace(n)) + 1_000_000)
    buffer = cp.full(lwork + GUARD, CANARY)
    _raise_unless_ok(lib.cusolverDnDsytrd(handle, _LOWER, n, K.data.ptr, n, d.data.ptr, e.data.ptr, tau.data.ptr,
                                          buffer.data.ptr, lwork, info.data.ptr), info)
    # the guard is compared on the host: a .all() over a true/false cupy array fails to compile with our CUDA 12.6
    if not np.all(cp.asnumpy(buffer[lwork:]) == CANARY):
        raise RuntimeError("cuSOLVER sytrd wrote past its workspace")
    return cp.asnumpy(d), cp.asnumpy(e), tau



# The target powers


def qt_vector_gpu(reflectors, tau, y):
    """Q^T y for one vector y: a numpy array (n,).

    Inputs:
    reflectors, tau: sytrd_gpu's (the n x n cupy array and the scale factors).
    y: the centred labels of the n events, numpy (n,).

    Method: Q = H_0 H_1 ... H_{n-2}, so Q^T y = H_{n-2} ... H_0 y, one reflection H_i = I - tau_i v_i v_i^T at a time
    on the GPU. LAPACK stores v_i as zeros up to entry i, a 1 at entry i + 1, and entries i + 2, ..., n - 1 in column
    i of the array below its first subdiagonal.
    """
    import cupy as cp

    n = len(y)
    q = cp.asarray(y, dtype=np.float64)
    for i in range(n - 1):
        v = reflectors[i + 2 :, i]  # v_i's entries below its unit entry
        s = tau[i] * (q[i + 1] + v @ q[i + 2 :])  # tau_i (v_i . q), with the unit entry written out
        q[i + 1] -= s
        q[i + 2 :] -= s * v
    return cp.asnumpy(q)


def target_powers(d, e, q):
    """p_j = (u_j . y)^2 / n for all n modes of K, largest eigenvalue first: a numpy array (n,). (T here is the
    tridiagonal matrix; the tail T(k) of tail_sum is another T.)

    Inputs:
    d, e: T's diagonal and off-diagonal (sytrd_gpu).
    q: Q^T y (qt_vector_gpu).

    Method: u_j = Q z_j with z_j the eigenvectors of T, so u_j . y = z_j . (Q^T y). All n eigenvectors of T come from
    LAPACK's dstemr (the MRRR algorithm, through scipy), an n x n array in host memory: 80 GB at n = 1e5. Where
    eigenvalues are degenerate to rounding, the single p_j within the cluster are arbitrary but their sum is not.
    Stops on a dstemr error or if it returns fewer than n eigenpairs.
    """
    from scipy.linalg import lapack

    n = len(d)
    e_n = np.append(e, 0.0)  # scipy's wrapper wants e of length n (the last entry is unused)
    lwork, liwork, info = lapack.dstemr_lwork(d, e_n, 0, 0.0, 0.0, 1, n, compute_v=1)
    m, w, Z, info = lapack.dstemr(d, e_n, 0, 0.0, 0.0, 1, n, compute_v=1, lwork=int(lwork), liwork=int(liwork))
    if info != 0 or m != n:
        raise RuntimeError(f"dstemr info = {info}, {m} of {n} eigenpairs")
    return ((Z.T @ q) ** 2 / n)[::-1]  # dstemr's order is ascending


def tail_sum(p):
    """T(k) = sum_{j >= k} p_j for k = 1, ..., len(p), from all n powers: a numpy array (n,).

    Method: summed from the smallest mode up, so that the small tail is not lost in rounding.
    """
    return np.cumsum(p[::-1])[::-1]
