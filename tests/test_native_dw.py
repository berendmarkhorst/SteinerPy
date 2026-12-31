"""Check all native labels against independent all-pairs shortest paths."""

import numpy as np
import networkx as nx
import pytest

from steinerpy import Problem
from steinerpy import dreyfus_wagner as dw

native = pytest.importorskip("_steinerpy_native")


@pytest.mark.parametrize("seed", range(8))
def test_native_matches_every_subset(seed):
    rng = np.random.default_rng(seed)
    graph = nx.gnm_random_graph(45, 70, seed=seed)
    for u, v in graph.edges:
        graph[u][v]["cost"] = float(rng.integers(8)) / 3
    graph.add_node(45)
    csr = nx.to_scipy_sparse_array(graph, weight="cost", format="csr")
    distances = nx.floyd_warshall_numpy(graph, weight="cost")
    base = [5, 1, 21, 33, 8, 39]
    offsets, heads = csr.indptr.astype("i"), csr.indices.astype("i")
    rows = native.forward(offsets, heads, csr.data, base, 4)
    assert np.array_equal(rows, native.forward(offsets, heads, csr.data, base, 1))
    for mask in range(1, len(rows)):
        if mask & (mask - 1):
            # Independent min-plus closure over all possible merge vertices.
            splits = [s for s in range(1, mask) if s & mask == s]
            merged = np.min([rows[s] + rows[mask ^ s] for s in splits], axis=0)
            expected = (merged[:, None] + distances).min(axis=0)
        else:
            expected = distances[base[mask.bit_length() - 1]]
        np.testing.assert_allclose(rows[mask], expected, rtol=1e-14)


def test_parallel_public_solve_preserves_order_and_thread_budget(monkeypatch):
    graph = nx.cycle_graph(200)
    graph.add_edges_from((i, (i + 11) % 200) for i in graph)
    terminals = list(range(0, 192, 16))
    problem = Problem(graph, terminals=terminals, preprocess=False)
    calls = []

    def record(*args):
        calls.append(args[-1])
        return native.forward(*args)

    monkeypatch.delenv("STEINERPY_DW_MAX_TERMINALS", raising=False)
    monkeypatch.setattr(dw, "_native_forward", record)
    monkeypatch.setattr("steinerpy._parallel.cpu_jobs", lambda: 10)
    monkeypatch.setenv("STEINERPY_THREADS", "3")
    results = [problem.get_solution(threads=t) for t in (None, 1, 4)]
    assert calls == [3, 1, 4]
    monkeypatch.setattr(dw, "_native_forward", None)
    cost, edges = dw.dreyfus_wagner(graph, terminals)
    for solution in results:
        assert solution.gap == 0 and solution.objective == cost
        assert solution.edges == edges


def test_invalid_csr_is_rejected_before_thread_start():
    offsets = np.array([0, 2, 1], dtype="i")
    heads = np.array([1], dtype="i")
    with pytest.raises(ValueError, match="offset"):
        native.forward(offsets, heads, np.ones(1), [0], 4)
    with pytest.raises(ValueError, match="arc"):
        native.forward(np.array([0, 1, 1], dtype="i"), heads, -np.ones(1), [0], 4)
