# To verify. Checked against the EnergyFlow package and matches.
"""Energy Flow Polynomials (EFPs) of every connected multigraph with at most V vertices and at most
D edges, for events with a fixed number of particles M; on request, without the graphs that vanish at that M.

Measure: z_i = E_i / sum_k E_k and theta_ij = 2 p_i.p_j / (E_i E_j) (Minkowski product), so an edge
of multiplicity m contributes theta_ij^m: the measure of EFP_3vertex_features_generation.py.

V = 3 is passed to EFP_3vertex_features_generation.py (next to this file): its columns are that
file's, bit for bit (minus the dropped ones when dropping is asked for). V = 2 and V >= 4 use the general code
here: graphs lists the graphs by brute force over vertex relabellings, efps_general computes each EFP
by vertex elimination (efp_eliminate): the particles at one vertex summed out at a time, each sum a batched matrix
product.
"""

import functools
import importlib.util
import itertools
from pathlib import Path

import numpy as np

CHUNK_BYTES = 2**28
G = np.diag([1.0, -1.0, -1.0, -1.0])
LETTERS = "abcdefgh"  # einsum indices of the vertices; "n" is the event index


# %% Graphs
# A graph on v vertices is (v, mults): mults has one entry per pair (a, b), a < b, in the order of
# pairs(v), giving the multiplicity of the edge between a and b. Its canonical form is the
# lexicographically smallest mults over all relabellings of the vertices, so that isomorphic
# graphs have the same (v, mults).


def pairs(v):
    """The pairs (a, b), a < b, of v vertices, in lexicographic order: a list of v (v - 1) / 2 tuples."""
    return [(a, b) for a in range(v) for b in range(a + 1, v)]


def relabellings(v):
    """Index arrays that relabel the vertices, one row per permutation: an int array (v!, number of pairs),
    with (relabelled mults) = mults[row]."""
    position = {pair: k for k, pair in enumerate(pairs(v))}
    return np.array(
        [
            [position[tuple(sorted((sigma[a], sigma[b])))] for a, b in pairs(v)]
            for sigma in itertools.permutations(range(v))
        ]
    )


def canonical(v, mults):
    """The canonical form of one graph, the smallest relabelled mults: a tuple of ints.

    Inputs:
    v: number of vertices.
    mults: edge multiplicities in the order of pairs(v).
    """
    mults = np.asarray(mults)
    return min(tuple(mults[idx]) for idx in relabellings(v))


def connected(v, mults):
    """Whether every vertex is reached from vertex 0 along edges of nonzero multiplicity.

    Inputs:
    v: number of vertices.
    mults: edge multiplicities in the order of pairs(v).
    """
    neighbours = {a: set() for a in range(v)}
    for (a, b), m in zip(pairs(v), mults):
        if m:
            neighbours[a].add(b)
            neighbours[b].add(a)
    reached, frontier = {0}, [0]
    while frontier:
        a = frontier.pop()
        new = neighbours[a] - reached
        reached |= new
        frontier += list(new)
    return len(reached) == v


def colourable(v, mults, M):
    """Whether the vertices can be coloured with M colours so that no edge joins two vertices of one colour.

    Inputs:
    v: number of vertices.
    mults: edge multiplicities in the order of pairs(v).
    M: number of colours (of particles).

    Method: for M < v, every colouring with vertex 0 of colour 0 is tried (M^(v-1) of them).
    """
    if M >= v:
        return True
    edges = [(a, b) for (a, b), m in zip(pairs(v), mults) if m]
    return any(
        all(colour[a] != colour[b] for a, b in edges)
        for colour in itertools.product(range(M), repeat=v)
        if colour[0] == 0
    )


def vectors_with_sum_at_most(length, total):
    """All vectors of `length` integers >= 0 with sum <= total: an int16 array (number of vectors, length),
    in lexicographic order, built one entry at a time."""
    rows = np.zeros((1, 0), dtype=np.int16)
    for _ in range(length):
        room = total - rows.sum(axis=1, dtype=np.int64) + 1  # values the next entry may take
        rows = np.repeat(rows, room, axis=0)
        offsets = np.repeat(np.cumsum(room) - room, room)
        rows = np.column_stack([rows, (np.arange(room.sum()) - offsets).astype(np.int16)])
    return rows


@functools.cache
def graphs_on(v, D):
    """The connected multigraphs with exactly v vertices, at most D edges and no vertex of degree 1, one
    canonical form per isomorphism class: a list of graphs (v, mults), ordered by the number of distinct
    edges, then by mults.

    Inputs:
    v: number of vertices, 2 to 5 at D = 20 (the codes below must fit int64).
    D: largest total edge multiplicity.

    Method: all mults with sum <= D are generated (by the multiplicity of pair (0, 1), to bound memory) and
    a graph is kept when no vertex has degree < 2, when it is connected, and when it equals its canonical
    form, tested on the codes mults @ weights, which order vectors with entries <= D as lexicographic
    order does.
    """
    n_pairs = len(pairs(v))
    if (D + 1) ** n_pairs > 2**63 - 1:
        raise ValueError(f"v = {v}, D = {D}: the codes of the graphs overflow int64")
    incidence = np.zeros((n_pairs, v), dtype=np.int16)  # 1 where vertex a is in pair k
    for k, (a, b) in enumerate(pairs(v)):
        incidence[k, a] = incidence[k, b] = 1
    weights = (D + 1) ** np.arange(n_pairs - 1, -1, -1, dtype=np.int64)
    kept = []
    for first in range(D + 1):
        rest = vectors_with_sum_at_most(n_pairs - 1, D - first)
        mults = np.column_stack([np.full(len(rest), first, dtype=np.int16), rest])
        mults = mults[(mults @ incidence >= 2).all(axis=1)]
        code = mults @ weights
        smallest = code.copy()
        for idx in relabellings(v)[1:]:
            np.minimum(smallest, mults[:, idx] @ weights, out=smallest)
        kept += [tuple(row) for row in mults[code == smallest].tolist() if connected(v, row)]
    kept.sort(key=lambda m: (sum(x > 0 for x in m), m))
    return [(v, m) for m in kept]


@functools.cache
def graphs(V, D, M=None, drop_noncolourable=False):
    """All connected multigraphs with 2 to V vertices, at most D edges and no vertex of degree 1, up to
    isomorphism, and only those colourable with M colours if drop_noncolourable: a list of graphs (v, mults),
    by v, then by the number of distinct edges, then by mults (for V = 3, label_v3 maps it onto the 3-vertex
    file's graphs(D)).

    Inputs:
    V: largest number of vertices.
    D: largest total edge multiplicity.
    M: the number of particles; needed only when drop_noncolourable.
    drop_noncolourable: whether to drop the graphs that cannot be coloured with M colours (colourable).

    Method: a graph that cannot be coloured with M colours puts, in every term of the sum over M particles,
    two adjacent vertices on one particle, where theta_ii = 2 m_i^2 / E_i^2, so for massless particles its
    EFP vanishes identically and dropping loses nothing (for a finite set of multiplicities pass the largest M;
    for showers, unbounded in M, keep everything), while for massive particles these EFPs are mass-driven
    features, not zero, and keeping them is a physics choice. A vertex of degree 1 (a leaf on a single edge)
    gives sum_i z_i theta_ij = 2 P.p_j / (E_tot E_j) = 2 for every j when the total 3-momentum is zero,
    whatever the masses, so its graph is twice the graph without the leaf, which is in the list; the
    3-vertex file drops them too (dimers from m = 2, paths from p = 2), and V = 2 here has dimers m = 2..D
    for the same reason.
    """
    if drop_noncolourable and M is None:
        raise ValueError("drop_noncolourable needs M")
    all_graphs = [g for v in range(2, V + 1) for g in graphs_on(v, D)]
    return [g for g in all_graphs if colourable(*g, M)] if drop_noncolourable else all_graphs


def label_v3(graph):
    """The 3-vertex file's label of a graph (v, mults) with v = 2 or 3 in canonical form: ("E", m), ("P", p, q)
    with p <= q the two edge multiplicities, or ("T", p, q, r)."""
    v, mults = graph
    if v == 2:
        return ("E", mults[0])
    if 0 in mults:
        return ("P",) + tuple(m for m in mults if m)
    return ("T",) + tuple(mults)


# %% EFPs


def measure(events):
    """z_i = E_i / sum E and theta_ij = 2 p_i.p_j / (E_i E_j) with the Minkowski product: arrays (n, M) and
    (n, M, M), for events (n, M, 4) with rows (E, px, py, pz)."""
    E = events[..., 0]
    z = E / E.sum(axis=1, keepdims=True)
    theta = 2 * np.einsum("nia,ab,njb->nij", events, G, events) / np.einsum("ni,nj->nij", E, E)
    return z, theta


def efp_one(z, theta, graph):
    """The EFP of one graph as its formula, sum over i_1..i_v of prod_a z_{i_a} prod_{a<b} theta_{i_a i_b}^{m_ab}:
    an array (n,). Costs n M^v; the reference for efps_general.

    Inputs:
    z, theta: measure(events).
    graph: (v, mults).
    """
    v, mults = graph
    subscripts = ["n" + LETTERS[a] for a in range(v)]
    operands = [z] * v
    for (a, b), m in zip(pairs(v), mults):
        if m:
            subscripts.append("n" + LETTERS[a] + LETTERS[b])
            operands.append(theta**m)
    return np.einsum(",".join(subscripts) + "->n", *operands)


def elimination_order(v, edges):
    """The vertices of a graph in the order they are summed out: at each step the vertex with the fewest neighbours
    among the vertices left (a greedy minimum-degree order); summing a vertex out joins its neighbours to each other,
    since the factor it leaves holds all of them.

    Inputs:
    v: number of vertices.
    edges: the pairs (a, b) with an edge.
    """
    neighbours = {a: set() for a in range(v)}
    for a, b in edges:
        neighbours[a].add(b)
        neighbours[b].add(a)
    order = []
    while neighbours:
        a = min(neighbours, key=lambda u: (len(neighbours[u]), u))
        for u in neighbours[a]:
            neighbours[u] |= neighbours[a] - {u}
            neighbours[u].discard(a)
        del neighbours[a]
        order.append(a)
    return order


# A factor is (axes, X): X an array (n, M, ..., M) with one particle axis per vertex in `axes` (a list of vertices),
# after the event axis. z is the factor ([a], z) of vertex a, theta^m the factor ([a, b], theta^m) of an edge.


def align(axes, X, target):
    """X transposed and expanded (length-1 axes) so that it broadcasts over the axes `target`, a list containing `axes`."""
    X = X.transpose([0] + [1 + axes.index(c) for c in target if c in axes])
    present = [c for c in target if c in axes]
    return X.reshape([X.shape[0]] + [X.shape[1 + present.index(c)] if c in axes else 1 for c in target])


def product(factors):
    """The elementwise product of factors over the union of their axes (in order of first appearance): a factor."""
    target = []
    for axes, _ in factors:
        target += [c for c in axes if c not in target]
    out = None
    for axes, X in factors:
        Y = align(axes, X, target)
        out = Y if out is None else out * Y
    return target, out


def sum_out(a, factors):
    """The sum over the particle at vertex a of the product of factors, all holding a: a factor without a.

    Method: a factor whose axes lie inside another's is multiplied into it elementwise; what remains is at most two
    groups (three or more: all but the first are multiplied into one), contracted over a by one batched matrix product
    with the shared axes as the batch.
    """
    factors = sorted(factors, key=lambda f: -len(f[0]))
    groups = []
    for axes, X in factors:
        for i, (group_axes, group_X) in enumerate(groups):
            if set(axes) <= set(group_axes):
                groups[i] = product([(group_axes, group_X), (axes, X)])
                break
        else:
            groups.append((list(axes), X))
    if len(groups) == 1:
        axes, X = groups[0]
        return [c for c in axes if c != a], X.sum(axis=1 + axes.index(a))
    (la, L), (ra, R) = groups[0], (product(groups[1:]) if len(groups) > 2 else groups[1])
    batch = [c for c in la if c in ra and c != a]  # axes of both groups: the batch of the matrix product
    lf, rf = [c for c in la if c not in ra], [c for c in ra if c not in la]  # the row and column axes
    dim = {c: L.shape[1 + la.index(c)] for c in la} | {c: R.shape[1 + ra.index(c)] for c in ra}
    n = L.shape[0]

    def size(axes):
        return int(np.prod([dim[c] for c in axes], dtype=np.int64))

    Lm = L.transpose([0] + [1 + la.index(c) for c in batch + lf + [a]]).reshape(n, size(batch), size(lf), dim[a])
    Rm = R.transpose([0] + [1 + ra.index(c) for c in batch + [a] + rf]).reshape(n, size(batch), dim[a], size(rf))
    out = batch + lf + rf
    return out, np.matmul(Lm, Rm).reshape([n] + [dim[c] for c in out])


def efp_eliminate(z, powers, graph):
    """The EFP of a graph by vertex elimination: an array (n,); equals efp_one, with no intermediate larger than
    n M^(treewidth + 1) instead of n M^v.

    Inputs:
    z: measure(events).
    powers: {m: theta^m}, arrays (n, M, M).
    graph: (v, mults).

    Method: the factors z of each vertex and theta^m of each edge; the vertices are summed out one at a time
    (elimination_order, sum_out), each leaving a factor on the vertex's neighbours; the factors left at the end are
    numbers per event, multiplied.
    """
    v, mults = graph
    edges = [(a, b, m) for (a, b), m in zip(pairs(v), mults) if m]
    factors = [([a], z) for a in range(v)] + [([a, b], powers[m]) for a, b, m in edges]
    for a in elimination_order(v, [(a, b) for a, b, _ in edges]):
        hold = [f for f in factors if a in f[0]]
        factors = [f for f in factors if a not in f[0]] + [sum_out(a, hold)]
    out = None
    for _, X in factors:
        out = X if out is None else out * X
    return out


def efps_general(events, V, D, drop_noncolourable=False):
    """The EFPs of graphs(V, D, M, drop_noncolourable) with M the events' number of particles: an array
    (n, number of those graphs), columns in their order.

    Inputs:
    events: (n, M, 4), every event with the same M particles, rows (E, px, py, pz).
    V: largest number of vertices.
    D: largest total edge multiplicity.
    drop_noncolourable: graphs.

    Method: each EFP is efp_eliminate; it equals efp_one, the direct formula.
    """
    z, theta = measure(events)
    powers = {m: theta**m for m in range(1, D + 1)}
    column = {g: c for c, g in enumerate(graphs(V, D, events.shape[1], drop_noncolourable))}
    out = np.empty((len(events), len(column)))
    for g, c in column.items():
        out[:, c] = efp_eliminate(z, powers, g)
    return out


def efps(events, V, D, drop_noncolourable=False):
    """The EFPs of graphs(V, D, M, drop_noncolourable) with M the events' number of particles: an array
    (n, number of those graphs), columns in their order; the 3-vertex file's columns for V = 3 (dropping, if
    asked, by a column mask), efps_general otherwise.

    Inputs:
    events: (n, M, 4), every event with the same M particles, rows (E, px, py, pz).
    V: largest number of vertices, >= 2.
    D: largest total edge multiplicity.
    drop_noncolourable: graphs.
    """
    if V < 2:
        raise ValueError("V must be at least 2")
    if V == 3:
        out = three_vertex_module().efps(events, D)
        if not drop_noncolourable:
            return out
        return out[:, [colourable(*g, events.shape[1]) for g in graphs(3, D)]]
    return efps_general(events, V, D, drop_noncolourable)


@functools.cache
def three_vertex_module():
    """EFP_3vertex_features_generation, imported from next to this file."""
    path = Path(__file__).parent / "EFP_3vertex_features_generation.py"
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# %% Events in slices


def efps_chunked(events, V, D, drop_noncolourable=False):
    """efps on slices of the events, joined in order; same input and output as efps.

    Method: efps holds D arrays (n, M, M) and a few of up to (n, M^(V-1)) (efp_eliminate's largest intermediate at
    most), so each slice gets at most CHUNK_BYTES of them; events are independent, so slicing changes no value. For
    V = 3 the slices are those of the 3-vertex file's efps_chunked.
    """
    n, M = events.shape[:2]
    rows = max(1, CHUNK_BYTES // (8 * (D * M**2 + 4 * M ** (V - 1))))
    return np.concatenate(
        [efps(events[i : i + rows], V, D, drop_noncolourable) for i in range(0, n, rows)]
    )
