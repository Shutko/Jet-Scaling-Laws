from concurrent.futures import ThreadPoolExecutor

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


def spectrum(F, depth=4, threads=1, driver="evd"):
    """lambda_k(N), the eigenvalues of K_ij = K(x_i, x_j) / N, largest first: shape (N,).

    eigh(K.T, overwrite_a=True) lets LAPACK work in K's own memory: K is symmetric, so K.T is
    the same matrix in the memory layout LAPACK wants, and no second N x N copy is made (51 GB at
    N = 80,000). check_finite=False skips a scan for NaNs. driver "evd": the LAPACK method of our
    Rorqual runs. eigh returns increasing eigenvalues; [::-1] makes lam[0] = lambda_1.
    """
    K = kernel_matrix(F, depth, threads)
    lam = scipy.linalg.eigh(
        K.T, eigvals_only=True, overwrite_a=True, check_finite=False, driver=driver
    )
    return lam[::-1]
