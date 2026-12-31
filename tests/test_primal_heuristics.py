"""Correctness tests for the Steiner primal-heuristic portfolio."""

import random

import networkx as nx
import pytest

from steinerpy import SteinerProblem
from steinerpy.primal_heuristics import (
    _bounded_kou_tree,
    connects_terminals,
    edges_cost,
    implied_profit_candidates,
    implied_profit_shortest_path,
    improve_steiner_tree,
)


def _random_labeled_tree(order, rng):
    """Build a labelled tree without depending on NetworkX's generator API."""
    sequence = [rng.randrange(order) for _ in range(order - 2)]
    degree = [1] * order
    for node in sequence:
        degree[node] += 1

    graph = nx.Graph()
    graph.add_nodes_from(range(order))
    for node in sequence:
        leaf = next(index for index, value in enumerate(degree) if value == 1)
        graph.add_edge(leaf, node)
        degree[leaf] -= 1
        degree[node] -= 1

    remaining = [node for node, value in enumerate(degree) if value == 1]
    graph.add_edge(*remaining)
    return graph


def test_sparse_kou_keeps_earliest_tied_source_and_groups_searches(monkeypatch):
    graph = nx.Graph()
    # Terminals 1 and 2 reach x first, but 0 is equally close via two edges.
    # Giving x to 1 instead would include the expensive direct edge (1, 2).
    graph.add_weighted_edges_from(
        [(0, "a", 1), ("a", "x", 1), (1, "x", 2), (2, "x", 2), (1, 2, 4)],
        weight="cost",
    )
    graph.add_edges_from((0, t) for t in range(3, 8))
    search = nx.single_source_dijkstra
    calls = []

    def record(graph, source, **kwargs):
        calls.append((source, kwargs["cutoff"]))
        return search(graph, source, **kwargs)

    monkeypatch.setattr(nx, "single_source_dijkstra", record)
    tree = _bounded_kou_tree(graph, range(8), "cost")
    assert set(tree.edges()) == set(graph.edges()) - {(1, 2)}
    assert calls == [(0, 4)]


@pytest.mark.skipif(
    tuple(map(int, nx.__version__.split(".")[:2])) < (3, 5),
    reason="Earlier NetworkX versions use different Kou tie ordering",
)
def test_kou_matches_networkx_order_with_ties_and_mixed_labels():
    from networkx.algorithms.approximation import steiner_tree

    for seed in range(32):
        rng = random.Random(seed)
        graph = nx.cycle_graph(32)
        graph.add_edges_from(rng.sample(range(32), 2) for _ in range(60))
        for u, v in graph.edges():
            graph[u][v].update(cost=float(rng.randint(1, 3)), weight=rng.randint(1, 4))
        if seed % 2:
            graph = nx.relabel_nodes(graph, {i: str(i) for i in range(0, 32, 3)})
        terminals = rng.sample(list(graph), rng.randint(8, 24))
        expected = steiner_tree(graph, terminals, weight="cost", method="kou")
        actual = _bounded_kou_tree(graph, terminals, "cost")
        assert list(actual.edges()) == list(expected.edges())


def test_kou_rejects_disconnected_or_unsupported_graphs():
    graph = nx.path_graph(9)
    assert _bounded_kou_tree(nx.MultiGraph(graph), range(8), "weight") is None
    graph.remove_edge(7, 8)
    assert _bounded_kou_tree(graph, range(8), "weight") is None
    assert _bounded_kou_tree(graph, range(9), "weight") is None


def test_kou_limits_searches_and_keeps_all_ties(monkeypatch):
    from networkx.algorithms.approximation import steiner_tree

    nodes = [i if i % 8 else f"v{i}" for i in range(33)]
    graph = nx.path_graph(nodes)
    for i, edge in enumerate(graph.edges()):
        graph.edges[edge]["cost"] = int(i % 4 != 0)
    terminals = nodes[::4]
    expected = steiner_tree(graph, terminals, weight="cost", method="kou")
    search = nx.single_source_dijkstra
    cutoffs = []

    def record(*args, **kwargs):
        cutoffs.append(kwargs.get("cutoff"))
        return search(*args, **kwargs)

    monkeypatch.setattr(nx, "single_source_dijkstra", record)
    kou = _bounded_kou_tree(graph, terminals, "cost")
    assert list(kou.edges()) == list(expected.edges())
    assert cutoffs == [3] * (len(terminals) - 1)


@pytest.mark.parametrize("fails", [False, True])
@pytest.mark.parametrize("costs", [[0.7, 0.3, 0.3] + [0.2] * 6, [1] * 8 + [2**53 + 1]])
def test_kou_falls_back_to_unrestricted_search(monkeypatch, fails, costs):
    from networkx.algorithms.approximation import steiner_tree

    graph = nx.path_graph(10)
    # 0.7 + (0.3 + 0.3) rounds just below (0.7 + 0.3) + 0.3.
    for edge, cost in zip(graph.edges(), costs):
        graph.edges[edge]["weight"] = cost
    terminals = [0, *range(3, 10)]
    expected = steiner_tree(graph, terminals, method="kou")
    problem = SteinerProblem(graph, [terminals], preprocess=False)

    def unavailable(*args):
        raise nx.NetworkXError("failed bounded search")

    if fails:
        monkeypatch.setattr("steinerpy.primal_heuristics._bounded_kou_tree", unavailable)
    candidates = problem._sph_candidates(graph, terminals)
    assert len(candidates) == 2 and candidates[0] == list(expected.edges())


def test_heuristic_skips_extra_candidates_after_matching_bound(monkeypatch):
    graph = nx.path_graph(33)
    nx.set_edge_attributes(graph, 1, "weight")
    problem = SteinerProblem(graph, [list(range(0, 33, 4))], preprocess=False)

    def unexpected(*args):
        pytest.fail("The mapped primal is already proven optimal")

    monkeypatch.setattr(problem, "_sph_candidates", unexpected)
    solution = problem.get_solution(exact=False)
    assert solution.objective == 32 and solution.gap == 0


def test_vertex_elimination_strictly_improves_and_stays_feasible():
    graph = nx.Graph()
    graph.add_edge("a", "x", weight=3)
    graph.add_edge("x", "c", weight=3)
    graph.add_edge("a", "b", weight=4)
    graph.add_edge("b", "c", weight=4)
    incumbent = [("a", "x"), ("x", "c"), ("a", "b")]

    result = improve_steiner_tree(
        graph,
        incumbent,
        ["a", "b", "c"],
        key_path_exchange=False,
    )

    assert result.vertex_eliminations == 1
    assert result.objective_before == 10
    assert result.objective_after == 8
    assert connects_terminals(result.edges, ["a", "b", "c"])


def test_voronoi_tree_lifts_shared_paths_and_zero_cost_ties():
    from steinerpy.primal_heuristics import _voronoi_tree

    graph = nx.Graph()
    graph.add_weighted_edges_from([
        ("root", 1, 0), (1, "a", 3), (1, "b", 3), (1, "c", 2),
        ("a", "b", 7), ("a", "c", 8),
    ], weight="cost")
    terminals = ["root", "a", "b", "c"]
    edges = _voronoi_tree(graph, terminals, "cost")
    tree = graph.edge_subgraph(edges)
    assert nx.is_tree(tree) and set(terminals) <= set(tree)
    assert len(edges) == 4 and tree.size(weight="cost") == 8
    graph.add_node("isolated")
    assert not _voronoi_tree(graph, terminals + ["isolated"], "cost")


def test_key_path_exchange_strictly_improves_and_stays_feasible():
    graph = nx.Graph()
    graph.add_edge("a", "x", weight=5)
    graph.add_edge("x", "b", weight=5)
    graph.add_edge("a", "y", weight=2)
    graph.add_edge("y", "b", weight=2)

    result = improve_steiner_tree(
        graph,
        [("a", "x"), ("x", "b")],
        ["a", "b"],
        vertex_elimination=False,
    )

    assert result.key_path_exchanges == 1
    assert result.objective_before == 10
    assert result.objective_after == 4
    assert connects_terminals(result.edges, ["a", "b"])


def test_local_search_rejects_infeasible_input():
    graph = nx.path_graph(4)
    nx.set_edge_attributes(graph, 1, "weight")
    with pytest.raises(ValueError, match="terminal-feasible"):
        improve_steiner_tree(graph, [(0, 1)], [0, 3])


def test_implied_profit_known_instance_is_feasible():
    graph = nx.Graph()
    graph.add_weighted_edges_from(
        [
            ("a", "v", 2),
            ("v", "b", 1),
            ("v", "c", 1),
            ("a", "b", 5),
            ("a", "c", 5),
        ]
    )
    edges = implied_profit_shortest_path(graph, ["a", "b", "c"])
    assert connects_terminals(edges, ["a", "b", "c"])
    assert edges_cost(graph, edges, "weight") == 4


def test_opt_in_portfolio_never_worsens_public_heuristic_solution(monkeypatch):
    monkeypatch.setenv("STEINERPY_DW_MAX_TERMINALS", "0")
    graph = nx.Graph()
    graph.add_weighted_edges_from(
        [
            ("a", "x", 5),
            ("x", "b", 5),
            ("a", "y", 2),
            ("y", "b", 2),
            ("x", "c", 2),
            ("y", "c", 2),
        ]
    )
    baseline = SteinerProblem(
        graph.copy(), [["a", "b", "c"]], preprocess=False
    ).get_solution(exact=False)
    problem = SteinerProblem(
        graph.copy(),
        [["a", "b", "c"]],
        preprocess=False,
        primal_local_search=True,
        implied_profit=True,
    )
    stronger = problem.get_solution(exact=False)

    assert stronger.objective <= baseline.objective + 1e-9
    assert connects_terminals(stronger.selected_edges, ["a", "b", "c"])
    stats = problem.heuristic_stats
    assert stats["objective_after"] <= stats["objective_before"]


@pytest.mark.parametrize("local_search,implied_profit", [(False, False), (True, True)])
def test_heuristic_cleanup_retains_terminals_removed_by_contraction(
    local_search, implied_profit
):
    graph = nx.Graph()
    graph.add_weighted_edges_from([
        (0, 3, 7), (0, 4, 7), (0, 6, 1), (0, 8, 1),
        (1, 2, 5), (1, 3, 9), (1, 7, 8), (2, 5, 7),
        (3, 6, 5), (4, 7, 8), (5, 6, 6), (5, 7, 4),
    ])
    terminals = [8, 2, 4, 6]
    problem = SteinerProblem(graph, [terminals], heavy=False)
    assert set(problem.terminal_groups[0]) != set(terminals)
    solution = problem.get_solution(
        exact=False, primal_local_search=local_search, implied_profit=implied_profit
    )
    tree = nx.Graph(solution.original_selected_edges)
    assert set(terminals) <= set(tree) and nx.is_tree(tree)
    assert solution.objective == sum(graph[u][v]["weight"] for u, v in tree.edges)
    assert solution.objective >= problem.get_solution().objective
    assert solution.gap >= 0


@pytest.mark.parametrize("seed", range(30))
def test_random_candidates_are_feasible_and_local_search_is_monotone(seed):
    rng = random.Random(seed)
    graph = _random_labeled_tree(9, rng)
    for u, v in graph.edges():
        graph[u][v]["weight"] = rng.randint(1, 9)
    for _ in range(10):
        u, v = rng.sample(list(graph), 2)
        if not graph.has_edge(u, v):
            graph.add_edge(u, v, weight=rng.randint(1, 9))
    terminals = rng.sample(list(graph), 4)

    from networkx.algorithms.approximation import steiner_tree

    initial = list(
        steiner_tree(graph, terminals, weight="weight", method="kou").edges()
    )
    result = improve_steiner_tree(graph, initial, terminals)
    assert connects_terminals(result.edges, terminals)
    assert result.objective_after <= result.objective_before + 1e-9

    candidates = implied_profit_candidates(graph, terminals)
    assert candidates
    for candidate in candidates:
        assert connects_terminals(candidate, terminals)
        assert edges_cost(graph, candidate, "weight") >= 0
