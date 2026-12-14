"""Uniform events: M massless particles drawn uniformly from the phase space of total four-momentum (Q, 0, 0, 0).

The uniform counterpart of a physics process at fixed M (the key's process "uniform"): no matrix element and no
shower, only the phase-space measure, so every configuration of M massless momenta that conserves (Q, 0, 0, 0) is
equally likely. Q is the key's ecm; the EFPs do not depend on it (z_i = E_i / sum E and theta_ij are scale free).
The uniform shower (M = "shower"): the same, with each event's M drawn from the final multiplicities of a Z shower
(generate_shower, save_shower).
"""

import numpy as np


def generate(n_events, seed, M, Q):
    """n_events events of M massless particles uniform in phase space with total four-momentum (Q, 0, 0, 0).

    Inputs:
    n_events: the number of events.
    seed: the random seed (numpy's default_rng).
    M: the number of particles, at least 2.
    Q: the total energy.

    Output: (n_events, M, 4), rows (E, px, py, pz), each row massless and each event summing to (Q, 0, 0, 0).

    Method: RAMBO (Kleiss, Stirling and Ellis 1986): M isotropic massless momenta q_i with energies drawn as
    -ln(u u'), u and u' uniform, are boosted and scaled to the total (Q, 0, 0, 0); the map is such that the result is
    uniform in phase space, with no weights.
    """
    assert M >= 2 and n_events >= 1 and Q > 0, (M, n_events, Q)
    rng = np.random.default_rng(seed)
    u = rng.random((4, n_events, M))
    cos_theta, phi, q0 = 2 * u[0] - 1, 2 * np.pi * u[1], -np.log(u[2] * u[3])
    sin_theta = np.sqrt(1 - cos_theta**2)
    q = q0[..., None] * np.stack([np.ones_like(cos_theta), sin_theta * np.cos(phi), sin_theta * np.sin(phi), cos_theta], axis=-1)
    total = q.sum(axis=1)  # (n_events, 4), the sum of the q_i
    mass = np.sqrt(total[:, 0] ** 2 - (total[:, 1:] ** 2).sum(axis=1))  # its invariant mass
    b = -total[:, 1:] / mass[:, None]  # the boost to the rest frame of the sum
    x, gamma = Q / mass, total[:, 0] / mass  # the scale to Q, and the boost's gamma
    a = 1 / (1 + gamma)
    bq = (q[:, :, 1:] * b[:, None, :]).sum(axis=-1)  # b . q_i
    E = x[:, None] * (gamma[:, None] * q[..., 0] + bq)
    p = x[:, None, None] * (q[:, :, 1:] + q[..., 0, None] * b[:, None, :] + (a[:, None] * bq)[..., None] * b[:, None, :])
    return np.concatenate([E[..., None], p], axis=-1)


def generate_shower(n_events, seed, hist, Q):
    """n_events uniform events whose multiplicities are drawn from a histogram: the events padded with rows of zeros to
    the largest multiplicity (n_events, M_max, 4), and the multiplicities (n_events,).

    Inputs:
    n_events, seed, Q: as generate; the seed draws the multiplicities and, as seed * 1000 + M, each multiplicity's momenta.
    hist: a dict M -> count (pipeline.multiplicity_histogram); M is drawn with probability count / sum of the counts.
    """
    Ms = np.array(sorted(hist))
    weights = np.array([hist[M] for M in Ms], float)
    M = np.random.default_rng(seed).choice(Ms, size=n_events, p=weights / weights.sum())
    events = np.zeros((n_events, M.max(), 4))
    for m in np.unique(M):
        rows = np.flatnonzero(M == m)
        events[rows, :m] = generate(len(rows), seed * 1000 + m, m, Q)
    return events, M


def save_shower(path, events, M, seed, Q):
    """The seed file of a uniform shower key, in the layout of gen_Zqq.save's final state: final_p (n_events, M_max, 4)
    padded with zeros, final_pdg (0: no particle id), final_M, seed, n_events, settings; no snapshots."""
    n = len(events)
    data = {"final_p": events, "final_pdg": np.zeros(events.shape[:2], np.int16), "final_M": M,
            "seed": np.array(seed), "n_events": np.array(n), "settings": np.array(["uniform shower", f"Q = {Q}"])}
    np.savez_compressed(path, **data)


def save(path, events, seed, M, Q):
    """The seed file of a uniform key, in the layout of gen_Zqq.save: snap<M-2>_event (every event, since all have M
    particles), snap<M-2>_p (n_events, M, 4), snap<M-2>_pdg (0: no particle id), final_* the same, seed, n_events,
    settings (M and Q as text)."""
    n = len(events)
    k = M - 2
    data = {"final_p": events, "final_pdg": np.zeros((n, M), np.int16), "final_M": np.full(n, M),
            f"snap{k}_event": np.arange(n), f"snap{k}_p": events, f"snap{k}_pdg": np.zeros((n, M), np.int16),
            "seed": np.array(seed), "n_events": np.array(n), "settings": np.array([f"uniform: M = {M}", f"Q = {Q}"])}
    np.savez_compressed(path, **data)
