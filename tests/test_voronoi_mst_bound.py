"""Node-only terminal-region MST lower bounds and original-tree certificates."""

from itertools import combinations, product

import networkx as nx
import pytest

from steinerpy.graph_reducer import (
    OrderedSet,
    _terminal_mst,
    _voronoi2,
    _voronoi_mst_bound,
    _voronoi_radii,
    bound_based_deletions,
    map_solution_to_original,
    preprocess_graph,
)
from tests.test_heavy_reductions import _groups_connected, _optimal_cost, _random_graph
from tests.test_node_replacement import _optimal_edge_set


def _minimum_tree_through(graph, terminals, vertex):
    """Independent edge-subset oracle, excluding removable nonterminal leaves."""
    edges = list(graph.edges())
    best = float("inf")
    for size in range(len(terminals) - 1, len(graph)):
        for selected in combinations(edges, size):
            tree = nx.Graph(selected)
            if (vertex not in tree or tree.degree(vertex) < 2
                    or not set(terminals).issubset(tree) or not nx.is_tree(tree)
                    or any(tree.degree(v) == 1 and v not in terminals for v in tree)):
                continue
            best = min(best, sum(graph[u][v]["weight"] for u, v in selected))
    return best


def _cluster_fixture():
    graph = nx.Graph()
    graph.add_weighted_edges_from([
        ("a", "b", 1), ("b", "c", 1), ("a", "c", 1),
        ("d", "e", 1), ("f", "g", 1),
        ("c", "path", 5), ("path", "d", 5), ("e", "f", 10),
        ("x", "a", 9), ("x", "b", 9), ("x", "c", 9),
    ])
    return graph, OrderedSet("abcdefg")


def test_unit_star_uses_region_costs_not_terminal_path_lengths():
    graph = nx.Graph()
    terminals = OrderedSet([0, "a", ("b", 2)])
    for terminal in terminals:
        graph.add_edge("center", terminal, length=1)
    vor = _voronoi2(graph, terminals, "length")
    bound = _voronoi_mst_bound(graph, terminals, vor[0], vor[1], "length")
    assert bound == 1
    assert vor[0]["center"] + vor[2]["center"] + bound == 3
    nodes, _ = bound_based_deletions(graph, terminals, "length", vor)
    assert "center" not in nodes
    # Substituting the terminal-distance MST would wrongly rule out the center.
    wrong_mst = _terminal_mst(graph, terminals, vor[0], vor[1], "length")
    wrong_costs = [data["weight"] for _, _, data in wrong_mst.edges(data=True)]
    assert sum(wrong_costs) - max(wrong_costs) + 2 == 4
    assert _optimal_cost(graph, [list(terminals)], "length") == 3


def test_mst_node_bound_stronger_than_radii_and_backmaps():
    graph, terminals = _cluster_fixture()
    vor = _voronoi2(graph, terminals, "weight")
    radii = sorted(_voronoi_radii(graph, vor[0], vor[1], "weight").values())
    radius_bound = sum(radii[:len(terminals) - 2])
    mst_bound = _voronoi_mst_bound(graph, terminals, vor[0], vor[1], "weight")
    optimum = _optimal_cost(graph, [list(terminals)])
    assert radius_bound == 5
    assert mst_bound == 9
    assert vor[0]["x"] + vor[2]["x"] + radius_bound <= optimum == 24
    assert vor[0]["x"] + vor[2]["x"] + mst_bound > optimum
    nodes, _ = bound_based_deletions(graph, terminals, "weight", vor)
    assert "x" in nodes

    reduced, tracker = preprocess_graph(
        graph, [list(terminals)], bound_based=True, contract=False,
    )
    assert "x" not in reduced
    reduced_cost, edges = _optimal_edge_set(reduced, [list(terminals)])
    mapped = map_solution_to_original(edges, tracker, reduced)
    assert reduced_cost == optimum
    assert _groups_connected(mapped, [list(terminals)])
    assert all(graph.has_edge(u, v) for u, v in mapped)
    assert sum(graph[u][v]["weight"] for u, v in mapped) == optimum
    assert frozenset(("c", "path")) in {frozenset(edge) for edge in mapped}
    assert frozenset(("path", "d")) in {frozenset(edge) for edge in mapped}


def test_zero_costs_keep_existing_radius_only_behavior():
    graph, terminals = _cluster_fixture()
    graph["a"]["b"]["weight"] = 0
    vor = _voronoi2(graph, terminals, "weight")
    assert _voronoi_mst_bound(graph, terminals, vor[0], vor[1], "weight") == 0
    nodes, _ = bound_based_deletions(graph, terminals, "weight", vor)
    assert "x" not in nodes


def test_disconnected_terminal_regions_skip_mst_bound():
    graph = nx.Graph()
    graph.add_weighted_edges_from([(0, 1, 2), (2, 3, 3)])
    terminals = OrderedSet([0, 1, 2, 3])
    vor = _voronoi2(graph, terminals, "weight")
    assert _voronoi_mst_bound(graph, terminals, vor[0], vor[1], "weight") == 0


def test_mst_bound_does_not_strengthen_edge_deletion(monkeypatch):
    graph, terminals = _cluster_fixture()
    # All vertices are terminals: there are no node deletions to mask edges.
    terminals = OrderedSet(graph)
    vor = _voronoi2(graph, terminals, "weight")
    _, original_edges = bound_based_deletions(graph, terminals, "weight", vor)
    monkeypatch.setattr("steinerpy.graph_reducer._voronoi_mst_bound", lambda *a: 1e9)
    _, strengthened_edges = bound_based_deletions(graph, terminals, "weight", vor)
    assert strengthened_edges == original_edges


@pytest.mark.parametrize("terminal_count, seed", [(3, seed) for seed in range(20)]
                         + [(4, seed) for seed in range(5)])
def test_node_bound_and_reductions_against_small_graph_oracle(terminal_count, seed):
    graph = _random_graph(6, .35, seed, wmax=6)
    terminals = OrderedSet(range(terminal_count))
    vor = _voronoi2(graph, terminals, "weight")
    bound = _voronoi_mst_bound(graph, terminals, vor[0], vor[1], "weight")
    for vertex in graph:
        if vertex not in terminals:
            through_vertex = _minimum_tree_through(graph, terminals, vertex)
            assert vor[0][vertex] + vor[2][vertex] + bound <= through_vertex
    optimum = _optimal_cost(graph, [list(terminals)])
    reduced, tracker = preprocess_graph(
        graph, [list(terminals)], bound_based=True, contract=False,
    )
    reduced_cost, edges = _optimal_edge_set(reduced, [list(terminals)])
    mapped = map_solution_to_original(edges, tracker, reduced)
    assert reduced_cost == optimum
    assert all(graph.has_edge(u, v) for u, v in mapped)
    assert _groups_connected(mapped, [list(terminals)])
    assert sum(graph[u][v]["weight"] for u, v in mapped) == optimum


def test_exhaustive_positive_four_node_graphs():
    pairs = list(nx.complete_graph(4).edges())
    terminals = OrderedSet([0, 1, 2])
    for choices in product((0, 1, 2), repeat=len(pairs)):
        graph = nx.Graph()
        graph.add_nodes_from(range(4))
        graph.add_weighted_edges_from(
            (u, v, cost) for (u, v), cost in zip(pairs, choices) if cost
        )
        if not nx.is_connected(graph):
            continue
        vor = _voronoi2(graph, terminals, "weight")
        bound = _voronoi_mst_bound(graph, terminals, vor[0], vor[1], "weight")
        assert vor[0][3] + vor[2][3] + bound <= _minimum_tree_through(graph, terminals, 3)
