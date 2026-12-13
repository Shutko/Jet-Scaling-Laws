import itertools

import numpy as np


def thrust(events):
    """T = max over unit vectors n of sum_i |p_i . n| / sum_i |p_i|, for each event: shape (n,).

    events: (n, M, 4), rows (E, px, py, pz); p_i is the 3-momentum. For signs s_i = +-1,
    sum_i s_i p_i . n is largest for n along sum_i s_i p_i, so
    T = max over the signs of |sum_i s_i p_i| / sum_i |p_i|: exact, from 2^(M-1) sign choices
    (s_1 = +1; flipping every sign gives the same length).
    """
    p = events[..., 1:]
    rest = np.array(list(itertools.product((1.0, -1.0), repeat=p.shape[1] - 1))).reshape(-1, p.shape[1] - 1)
    signs = np.hstack([np.ones((len(rest), 1)), rest])
    longest = np.linalg.norm(np.einsum("sm,nmc->nsc", signs, p), axis=2).max(axis=1)
    return longest / np.linalg.norm(p, axis=2).sum(axis=1)


TARGETS = {"thrust": thrust}
