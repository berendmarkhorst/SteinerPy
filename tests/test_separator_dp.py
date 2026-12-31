"""Check separator DP against exhaustive choices of Steiner vertices."""

import itertools
import math
import random
import time

import networkx as nx
import pytest

from steinerpy import Problem, _separator_dp as dp


def _check_optimum(graph, terminals):
    optional = set(graph) - set(terminals)
    best = math.inf
    for size in range(len(optional) + 1):
        for extra in itertools.combinations(optional, size):
            subgraph = graph.subgraph([*terminals, *extra])
            if nx.is_connected(subgraph):
                tree = nx.minimum_spanning_tree(subgraph, weight="cost")
                best = min(best, tree.size(weight="cost"))

    edges = dp.separator_tree(graph, terminals, "cost", math.inf)
    assert edges is not None
    tree = graph.edge_subgraph(edges)
    assert tree.number_of_edges() == len(edges)
    assert nx.is_tree(tree)
    assert set(terminals) <= set(tree)
    assert tree.size(weight="cost") == best
    return best


@pytest.mark.parametrize("seed", range(16))
def test_random_graphs_with_and_without_rank_pruning(monkeypatch, seed):
    rng = random.Random(seed)
    graph = nx.gnp_random_graph(8, 0.35, seed=seed)
    nx.add_cycle(graph, list(graph))
    for _, _, data in graph.edges(data=True):
        data["weight"] = 100
        if rng.random() < 0.8:
            data["cost"] = rng.randrange(5)
    terminals = rng.sample(list(graph), 2 + seed % 7)
    for threshold in (math.inf, 1):
        monkeypatch.setattr(dp, "_MIN_RANK_STATES", threshold)
        optimum = _check_optimum(graph, terminals)
    pruned = dp._prune(graph, terminals, "cost", math.inf)
    assert _check_optimum(pruned, terminals) == optimum


def test_terminal_articulation_with_mixed_labels():
    graph = nx.Graph()
    graph.add_edge(1, "1")  # missing cost defaults to one
    graph.add_edge("1", ("hub",), cost=0)
    graph.add_edge(1, ("hub",), cost=5)
    for v in ("a", "b", "c"):
        graph.add_edge(("hub",), v, cost=2)
    graph.add_edge("a", "b", cost=0)
    _check_optimum(graph, [("hub",), "a", 1, "b", "c"])


def test_zero_cost_cycles_under_rank_pruning(monkeypatch):
    graph = nx.complete_graph(6)
    nx.set_edge_attributes(graph, 0, "cost")
    monkeypatch.setattr(dp, "_MIN_RANK_STATES", 1)
    _check_optimum(graph, list(graph))


@pytest.mark.parametrize("cost", [0.5, -1, math.inf, math.nan])
def test_unsupported_costs_fall_back(cost):
    graph = nx.path_graph(3)
    graph[0][1]["cost"] = cost
    assert dp.separator_tree(graph, [0, 2], "cost", math.inf) is None


def test_pair_limit_aborts_instead_of_returning_partial_edges(monkeypatch):
    graph = nx.cycle_graph(6)
    monkeypatch.setattr(dp, "_MAX_PAIRS", 1)
    assert dp.separator_tree(graph, [0, 2, 4], "cost", math.inf) is None


def test_expired_deadline():
    graph = nx.cycle_graph(6)
    assert dp.separator_tree(graph, [0, 2, 4], "cost", time.monotonic() - 1) is None


def test_too_wide():
    graph = nx.complete_graph(24)
    assert dp.separator_tree(graph, list(graph), "cost", math.inf) is None


def test_disconnected_terminals_including_isolated_vertex():
    graph = nx.path_graph(5)
    graph.remove_edge(1, 2)
    assert dp.separator_tree(graph, [0, 4], "cost", math.inf) is None
    graph.add_edge(1, 2)
    graph.add_node(5)
    assert dp.separator_tree(graph, [0, 4, 5], "cost", math.inf) is None


def test_dual_deletions_expose_small_separators_without_mutating_input():
    graph = nx.complete_graph(24)
    nx.set_edge_attributes(graph, 100, "cost")
    nx.add_path(graph, range(24), cost=1)
    terminals = [0, 11, 23]
    assert dp._order(graph, terminals) is None
    edges = dp.separator_tree(graph, terminals, "cost", math.inf)
    assert set(edges) == set(nx.path_graph(24).edges)
    assert graph.number_of_edges() == 276


def _many_terminals():
    graph = nx.complete_bipartite_graph(2, 18)
    for u, v in graph.edges:
        graph[u][v]["cost"] = 2 + u
    graph.add_edge(20, 2, cost=5)
    return Problem(graph, terminals=list(range(2, 21)), weight="cost")


def test_separator_dispatch_restores_fixed_edges(monkeypatch):
    monkeypatch.delenv("STEINERPY_DW_MAX_TERMINALS", raising=False)
    monkeypatch.setattr("steinerpy.objects.build_model",
                        lambda *a, **k: pytest.fail("unnecessary MIP"))
    problem = _many_terminals()
    assert problem.implementation.reduction_tracker.fixed_cost == 5
    solution = problem.get_solution()
    assert solution.objective == 41 and solution.gap == 0
    assert nx.is_tree(nx.Graph(solution.edges))
    assert frozenset((20, 2)) in map(frozenset, solution.edges)


def test_dp_disabled_or_aborted_keeps_model_path(monkeypatch):
    problem = _many_terminals()
    monkeypatch.setenv("STEINERPY_DW_MAX_TERMINALS", "0")
    calls = []
    monkeypatch.setattr(dp, "separator_tree", lambda *args: calls.append(args))
    assert problem.get_solution().objective == 41
    assert not calls
    monkeypatch.delenv("STEINERPY_DW_MAX_TERMINALS")
    assert problem.get_solution(exact=False).objective >= 41
    assert not calls
    assert problem.get_solution().objective == 41
    assert len(calls) == 1


def test_heuristic_solves_narrow_grid_and_restores_contractions(monkeypatch):
    monkeypatch.setenv("STEINERPY_DW_MAX_TERMINALS", "11")
    graph = nx.grid_2d_graph(240, 4)
    rng = random.Random(44)
    for u, v in graph.edges:
        graph[u][v]["cost"] = rng.randrange(1, 10)
    terminals = [(i, j) for i in range(240) for j in (0, 3)]
    full = Problem(graph, terminals=terminals, weight="cost", dp_aware=False)
    early = Problem(graph, terminals=terminals, weight="cost", dp_aware=True)
    assert len(early.implementation.graph) > len(full.implementation.graph)
    monkeypatch.setattr(early.implementation, "_sph_candidates",
                        lambda *args: pytest.fail("unnecessary metric closure"))
    result = early.get_solution(exact=False)
    tree = graph.edge_subgraph(result.edges)
    assert result.gap == 0
    assert nx.is_tree(tree) and set(terminals) <= set(tree)
    assert tree.size(weight="cost") == result.objective == full.get_solution().objective


def test_restricted_tree_is_only_an_upper_bound(monkeypatch):
    from steinerpy.dual_ascent import dual_ascent

    monkeypatch.setenv("STEINERPY_DW_MAX_TERMINALS", "11")
    graph = nx.complete_graph(24)
    nx.set_edge_attributes(graph, 100, "cost")
    nx.add_path(graph, range(24), cost=1)
    terminals = [0, 11, 23]
    problem = Problem(graph, terminals=terminals, weight="cost", preprocess=False)
    ascent = dual_ascent(problem.implementation)
    candidate, proven = dp.primal_candidate(graph, terminals, "cost", ascent, math.inf)
    assert set(candidate) == set(nx.path_graph(24).edges)
    assert not proven
    monkeypatch.setattr(dp, "_MAX_PAIRS", 1)
    assert dp.primal_candidate(graph, terminals, "cost", ascent, math.inf) == (None, False)
