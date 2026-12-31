"""Exact Steiner tree dynamic program for few terminals.

Implements the Dreyfus–Wagner (1971) dynamic program in the
Erickson–Monma–Veinott (1987) formulation: labels ``l(S, v)`` — the cost of a
minimum Steiner tree spanning terminal subset ``S`` plus vertex ``v`` — are
computed by *merging* two complementary sub-labels at ``v`` and *growing*
merged labels along shortest paths.  Complexity ``O(3^k · n + 2^k · (m + n log
n))`` for ``k`` terminals, which for small ``k`` (roughly ``k <= 11``) solves
the instance outright and can avoid ILP overhead.  This DP + reductions is the
approach behind the winning solvers of the PACE 2018 Steiner tree challenge.

The portable implementation is vectorised: the merge step is elementwise ``numpy`` over
all vertices, and the grow step is one ``scipy`` Dijkstra per subset from a
*virtual source* connected to every vertex with its merged label as arc cost —
a standard trick to run Dijkstra with initial potentials.  scipy is required
(callers gate on :data:`steinerpy._fastgraph.HAS_SCIPY`).
The optional native forward pass distributes equal-cardinality subsets across
threads, sharing the graph and the completed subset labels.

Only the subset label arrays are retained during the forward pass.
Reconstruction recomputes split choices and shortest-path predecessors for the
states actually visited by the final tree, trading a small amount of final
work for lower peak memory.
"""

from __future__ import annotations

import os
from typing import Hashable, List, Tuple

from ._fastgraph import HAS_SCIPY

try:
    from _steinerpy_native import forward as _native_forward
except ImportError:
    _native_forward = None

if HAS_SCIPY:  # pragma: no branch
    import numpy as np
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra as _sp_dijkstra


_MAX_LABELS = 50_000_000


def dw_max_terminals(n: int = 0) -> int:
    """Terminal-count ceiling for auto-selecting the DP over the ILP.

    The DP is exponential in the terminal count (``3^k`` merge work and ``2^k``
    Dijkstra runs), so it is only auto-selected for ``k`` up to this bound.
    Configure with ``STEINERPY_DW_MAX_TERMINALS`` (``0`` disables the DP).
    """
    env = os.environ.get("STEINERPY_DW_MAX_TERMINALS")
    if env is not None:
        try:
            return max(0, int(env))
        except ValueError:
            pass
    if _native_forward is None:
        return 11
    # Compare estimated merge work with a 12-terminal table at the memory limit.
    budget = (_MAX_LABELS // (1 << 11) - 1) * 3**11
    for k in range(16, 12, -1):
        if n * 3**(k - 1) <= budget:
            return k
    return 12


def dw_size_eligible(n: int, k: int) -> bool:
    """Share the DP availability and size guards with reduction scheduling."""
    from ._fastgraph import HAS_SCIPY

    return (HAS_SCIPY and 2 <= k <= dw_max_terminals(n)
            and (1 << (k - 1)) * (n + 1) <= _MAX_LABELS)


def dreyfus_wagner(graph, terminals: List[Hashable], weight: str = "weight", *, threads=None
                   ) -> Tuple[float, List[Tuple]]:
    """Exact minimum Steiner tree via the Dreyfus–Wagner/EMV dynamic program.

    :param graph: undirected ``networkx`` graph with non-negative edge weights.
    :param terminals: terminals to connect (duplicates are ignored).
    :param weight: edge-weight attribute (missing weights default to 1).
    :param threads: thread budget for the optional native forward pass.
    :returns: ``(cost, edges)`` of a minimum Steiner tree, with ``cost``
        recomputed from the returned edge set.  ``(inf, [])`` when the
        terminals are not connected in ``graph``.
    :raises RuntimeError: when scipy is not available.
    """
    if not HAS_SCIPY:
        raise RuntimeError("dreyfus_wagner requires scipy")

    negative = [
        (u, v, data.get(weight, 1))
        for u, v, data in graph.edges(data=True)
        if data.get(weight, 1) < 0
    ]
    if negative:
        raise ValueError(
            "dreyfus_wagner requires non-negative edge weights; "
            f"found {negative[:5]}{' ...' if len(negative) > 5 else ''}."
        )

    terminals = list(dict.fromkeys(terminals))
    if len(terminals) <= 1:
        return 0.0, []

    nodes = list(graph.nodes())
    ni = {v: i for i, v in enumerate(nodes)}
    n = len(nodes)
    virtual = n  # extra source node used by the grow step

    tails: List[int] = []
    heads: List[int] = []
    costs: List[float] = []
    for u, v, data in graph.edges(data=True):
        c = float(data.get(weight, 1))
        ui, vi = ni[u], ni[v]
        tails += (ui, vi)
        heads += (vi, ui)
        costs += (c, c)
    # No arc enters the virtual source, so real-terminal searches can share
    # the same CSR even while we replace its last row for each grow step.
    tails.extend([virtual] * n)
    heads.extend(range(n))
    costs.extend([np.inf] * n)
    graph_csr = csr_matrix(
        (np.asarray(costs, dtype=np.float64),
         (np.asarray(tails, dtype=np.int32), np.asarray(heads, dtype=np.int32))),
        shape=(n + 1, n + 1),
    )
    del tails, heads, costs

    t_idx = [ni[t] for t in terminals]
    root = t_idx[-1]
    base = t_idx[:-1]  # terminals carried in the subset masks
    kb = len(base)
    full = (1 << kb) - 1

    # The sorted virtual row contains exactly one arc per real vertex.
    best = graph_csr.data[graph_csr.indptr[virtual]:]
    scratch = np.empty(n)

    def grow(mask, return_predecessors=False):
        # Enumerate nonempty subsets omitting the lowest bit, one per split.
        rest = mask ^ (mask & -mask)
        sub = rest
        best.fill(np.inf)
        while sub:
            np.add(labels[sub], labels[mask ^ sub], out=scratch)
            np.minimum(best, scratch, out=best)
            sub = (sub - 1) & rest

        return _sp_dijkstra(graph_csr, directed=True, indices=virtual,
                            return_predecessors=return_predecessors)

    entries = (full + 1) * (n + 1)
    if (_native_forward is not None and entries <= _MAX_LABELS
            and graph_csr.indices.dtype == np.int32):
        from .mathematical_model import _resolve_threads
        from ._parallel import cpu_jobs

        jobs = min(_resolve_threads(threads) or 4, cpu_jobs(), 8)
        # Avoid thread startup for small tables. The last CSR row is virtual.
        end = graph_csr.indptr[virtual]
        labels = _native_forward(
            graph_csr.indptr[:-1], graph_csr.indices[:end], graph_csr.data[:end],
            base, jobs if entries >= 65536 else 1,
        )
    else:
        labels = [None] * (full + 1)
        for i, ti in enumerate(base):
            labels[1 << i] = _sp_dijkstra(graph_csr, directed=True, indices=ti)[:n]
        for mask in range(1, full + 1):
            if mask & (mask - 1):  # singletons already done
                labels[mask] = grow(mask)[:n]

    total = labels[full][root]
    if not np.isfinite(total):
        return float("inf"), []

    # Reconstruction: recompute a predecessor array only for states on the
    # chosen tree. Walk grow predecessors back to the subtree base, then
    # recompute the canonical split at that one vertex.
    edge_keys = set()
    stack = [(full, root)]
    while stack:
        mask, v = stack.pop()
        if mask & (mask - 1) == 0:
            source = base[mask.bit_length() - 1]
            _dist, pred = _sp_dijkstra(
                graph_csr, directed=True, indices=source,
                return_predecessors=True,
            )
            w = v
            while w != source:
                u = int(pred[w])
                edge_keys.add((u, w) if u < w else (w, u))
                w = u
            continue

        low = mask & -mask
        _dist, pred = grow(mask, return_predecessors=True)
        w = v
        while True:
            u = int(pred[w])
            if u == virtual:
                chosen = 0
                chosen_cost = np.inf
                sub = (mask - 1) & mask
                while sub:
                    if sub & low:
                        candidate = labels[sub][w] + labels[mask ^ sub][w]
                        if candidate < chosen_cost:
                            chosen_cost = candidate
                            chosen = sub
                    sub = (sub - 1) & mask
                stack.append((chosen, w))
                stack.append((mask ^ chosen, w))
                break
            edge_keys.add((u, w) if u < w else (w, u))
            w = u

    # The union of the reconstructed subtrees attains the DP optimum, so the
    # recomputed cost equals `total` (up to float noise); return the recomputed
    # value so the objective always matches the returned edge set.
    edges: List[Tuple] = []
    cost = 0.0
    for a, b in edge_keys:
        u, v = nodes[a], nodes[b]
        cost += float(graph[u][v].get(weight, 1))
        edges.append((u, v))
    return cost, edges
