"""Compare native separation with SciPy, including cut and arc order."""

import random
from types import SimpleNamespace

import networkx as nx
import pytest

from steinerpy import mathematical_model as mm

native = pytest.importorskip("_steinerpy_native")


def test_native_worker_budget_and_override(monkeypatch):
    monkeypatch.delenv("STEINERPY_SEP_THREADS", raising=False)
    assert mm._sep_thread_count(4) == 4
    assert mm._sep_thread_count(16) == 8
    monkeypatch.setenv("STEINERPY_SEP_THREADS", "1")
    assert mm._sep_thread_count(4) == 1


def test_native_batches_keep_terminal_order_across_chunks():
    graph = nx.DiGraph((0, t) for t in range(1, 260))
    terminals = list(reversed(range(1, 260)))
    problem = SimpleNamespace(
        nodes=list(graph),
        arcs=list(graph.edges),
        roots=[0],
        terminal_groups=[[0, *terminals]],
    )
    values = {(0, a): 0.5 for a in graph.edges}
    cuts = mm.find_violated_cuts_from_values(problem, values, {(0, 0): 1}, threads=4)
    assert cuts == [(0, 0, [(0, t)]) for t in terminals]


def test_many_augmentations_retry_only_that_sink_with_scipy(monkeypatch):
    graph = nx.DiGraph()
    graph.add_edges_from((0, i) for i in range(1, 41))
    graph.add_edges_from((i, 41) for i in range(1, 41))
    problem = SimpleNamespace(
        nodes=list(graph),
        arcs=list(graph.edges),
        roots=[0],
        terminal_groups=[[0, 41, *range(1, 9)]],
    )
    values = {(0, a): 0.025 for a in graph.edges}
    calls = []
    original = mm.min_cut_scipy

    def record(matrix, source, sink, **kwargs):
        calls.append(sink)
        return original(matrix, source, sink, **kwargs)

    monkeypatch.setattr(mm, "min_cut_scipy", record)
    monkeypatch.setenv("STEINERPY_NESTED_CUTS", "0")
    cuts = mm.find_violated_cuts_from_values(problem, values, {(0, 0): 1}, threads=4)
    assert cuts == [(0, 0, [(0, t)]) for t in range(1, 9)]
    assert calls == [41]


@pytest.mark.parametrize("back_cuts", [False, True])
@pytest.mark.parametrize(
    "seed,eps,rounds", [(None, 0, 2), (4, 1e-6, 0), (7, 1e-6, 2), (31, 0, 1)]
)
def test_native_matches_ordered_scipy_cuts(monkeypatch, seed, eps, rounds, back_cuts):
    monkeypatch.setenv("STEINERPY_NESTED_CUTS", str(rounds))
    graph = nx.path_graph(29, create_using=nx.DiGraph)
    if seed is not None:
        graph.add_edges_from(nx.gnm_random_graph(29, 88, seed, directed=True).edges)
    graph.add_node(29)  # No incoming arc can connect this terminal.
    groups = [[0, *range(27, 4, -2)], [1, *range(6, 29, 2), 29]]
    arcs = list(graph.edges)
    rng = random.Random(seed or 0)
    rng.shuffle(arcs)  # The model's column order can differ from CSR order.
    problem = SimpleNamespace(
        nodes=list(graph), arcs=arcs, roots=[0, 1], terminal_groups=groups
    )
    # No arc alone meets either source's largest demand, so both batches run.
    choices = [0] if seed is None else [0, 0.000001, 0.125, 0.25, 0.5]
    values = {(k, a): rng.choice(choices) for k in range(2) for a in arcs}
    demands = {(0, 0): 1.0, (0, 1): 0.375, (1, 1): 0.75}

    def separate(threads):
        return mm.find_violated_cuts_from_values(
            problem,
            values,
            demands,
            eps=eps,
            back_cuts=back_cuts,
            threads=threads,
            integral_cuts=False,
        )

    monkeypatch.setattr(mm, "_native_cuts", None)
    expected = separate(1)
    if seed is None:
        first = [(0, 1)] + ([(26, 27)] if back_cuts else []) + [(1, 2), (2, 3)]
        assert expected[: len(first)] == [(0, 0, [a]) for a in first]

    calls = []

    def record(*args, **kwargs):
        calls.append(True)
        return native.cuts(*args, **kwargs)

    monkeypatch.setattr(mm, "_native_cuts", record)
    for threads in (1, 4):
        calls.clear()
        assert separate(threads) == expected
        assert calls
