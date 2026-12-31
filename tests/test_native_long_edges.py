"""Validate the compiled long-edge path and preservation of its work cap."""
import random

import networkx as nx
import pytest

from steinerpy import graph_reducer as gr


@pytest.mark.parametrize('seed', [4, 17, 31])
def test_scipy_long_edges_match_python_and_shortest_paths(seed, monkeypatch):
    monkeypatch.setattr(gr, "_native_long_edges", None)
    graph = nx.gnm_random_graph(160, 800, seed=seed)
    rng = random.Random(seed)
    for u, v in graph.edges:
        graph[u][v]['cost'] = rng.randrange(21)  # includes zero and equal-cost paths
    calls = []
    original = gr._long_edge_deletions_scipy
    def record(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)
    monkeypatch.setattr(gr, '_long_edge_deletions_scipy', record)
    native = gr.long_edge_deletions(graph, weight='cost', jobs=1)
    assert calls
    monkeypatch.setattr(gr, 'HAS_SCIPY', False)
    python = gr.long_edge_deletions(graph, weight='cost', jobs=1)
    expected = set()
    for u in graph:
        distances = nx.single_source_dijkstra_path_length(graph, u, weight='cost')
        for v, attrs in graph[u].items():
            if distances[v] < attrs['cost'] - 1e-9:
                expected.add((u, v))
    assert native == python == expected
    assert list(native) == list(python)  # preserve deterministic deletion order


@pytest.mark.parametrize('nodes,edges,cap', [(160, 800, 4), (50, 200, 2000), (160, 200, 2000)])
def test_work_cap_and_small_sparse_graphs_use_python(nodes, edges, cap, monkeypatch):
    monkeypatch.setattr(gr, "_native_long_edges", None)
    graph = nx.gnm_random_graph(nodes, edges, seed=6)
    nx.set_edge_attributes(graph, 1, 'weight')
    def unexpected(*args, **kwargs):
        pytest.fail('Native Dijkstra must not bypass the work cap or size/density gates')
    monkeypatch.setattr(gr, '_long_edge_deletions_scipy', unexpected)
    assert gr.long_edge_deletions(graph, max_settle=cap, jobs=1) == set()


def test_sparse_search_skips_pool_unless_requested(monkeypatch):
    from steinerpy import _parallel

    monkeypatch.setattr(gr, "_native_long_edges", None)
    workers = []

    def record(fn, items, jobs, shared, min_items):
        assert len(items) >= min_items
        workers.append(jobs)
        return []

    monkeypatch.setattr(_parallel, "pmap", record)
    monkeypatch.setattr(_parallel, "cpu_jobs", lambda: 8)
    monkeypatch.delenv("STEINERPY_REDUCE_JOBS", raising=False)
    graph = nx.cycle_graph(2000)
    gr.long_edge_deletions(graph)
    monkeypatch.setenv("STEINERPY_REDUCE_JOBS", "3")
    gr.long_edge_deletions(graph)
    gr.long_edge_deletions(graph, jobs=2)
    assert workers == [1, 3, 2]


@pytest.mark.skipif(gr._native_long_edges is None, reason="requires native extension")
@pytest.mark.parametrize("cap", [0, 1, 2, 5, 2000])
def test_threaded_long_edges_keep_bounded_search_order(cap, monkeypatch):
    graph = nx.gnm_random_graph(160, 800, seed=82)
    graph = nx.relabel_nodes(graph, {0: "a", 1: (1,)})
    rng = random.Random(17)
    for _, _, attrs in graph.edges(data=True):
        attrs["cost"] = rng.choice([0, 0.125, 1.0, 1.0000000001, 2.0])
    graph.add_edge("a", "a", cost=3)
    with monkeypatch.context() as patch:
        patch.setattr(gr, "_native_long_edges", None)
        patch.setattr(gr, "HAS_SCIPY", False)
        expected = gr.long_edge_deletions(graph, "cost", max_settle=cap, jobs=1)
    for jobs in (1, 4):
        actual = gr.long_edge_deletions(graph, "cost", max_settle=cap, jobs=jobs)
        assert list(actual) == list(expected)


def test_native_long_edge_worker_settings(monkeypatch):
    workers = []

    def record(rows, cap, eps, jobs):
        workers.append(jobs)
        return [[] for _ in rows]

    monkeypatch.setattr(gr, "_native_long_edges", record)
    monkeypatch.setenv("STEINERPY_REDUCE_JOBS", "3")
    graph = nx.cycle_graph(2000)
    gr.long_edge_deletions(graph)
    gr.long_edge_deletions(graph, jobs=1)
    gr.long_edge_deletions(graph, jobs=12)
    assert workers == [3, 1, 8]


@pytest.mark.skipif(gr._native_long_edges is None, reason="requires native extension")
def test_native_long_edges_check_adjacency_before_search():
    for row in [[(1, 2.0)], [(-1, 0.0)], [(0, -1.0)]]:
        with pytest.raises(ValueError):
            gr._native_long_edges([row], 1, 0.0, 1)
