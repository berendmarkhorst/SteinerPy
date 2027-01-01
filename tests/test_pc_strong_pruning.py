"""Strong pruning against exhaustive connected-subtree enumeration."""

from itertools import combinations
import random

import networkx as nx
import pytest

from steinerpy.pc_reductions import pcstp_primal_upper_bound
from steinerpy.pc_transform import (
    _insert_prizes, _pruning_forest, _strong_prune_tree, refine_pcstp_tree,
)


def retained_payoff(graph, edges, nodes, prizes, weight="weight"):
    return sum(prizes.get(v, 0) for v in nodes) - sum(
        graph[u][v].get(weight, 1) for u, v in edges
    )


def test_whole_branch_pruning_improves_leaf_pruning():
    graph = nx.Graph()
    graph.add_weighted_edges_from([
        ("r", "t", 1), ("r", "u", 5), ("u", "a", 1), ("u", "b", 1)
    ])
    prizes = {"r": 10, "t": 10, "u": 0, "a": 3, "b": 3}
    edges, nodes, objective = refine_pcstp_tree(
        graph, list(graph.edges), list(graph), prizes
    )
    assert set(nodes) == {"r", "t"}
    assert {frozenset(e) for e in edges} == {frozenset(("r", "t"))}
    assert objective == 7  # leaf pruning keeps every edge and returns 8
    assert pcstp_primal_upper_bound(graph, prizes) == 7


@pytest.mark.parametrize("seed", range(64))
def test_matches_exhaustive_subtrees_in_signed_forests(seed):
    rng = random.Random(seed)
    graph = nx.Graph()
    graph.add_nodes_from(range(7))
    for v in range(1, 7):
        if rng.random() < 0.8:
            graph.add_edge(v, rng.randrange(v), cost=rng.randint(-4, 8))
    prizes = {v: rng.randint(-3, 10) for v in graph}
    expected = 0  # empty tree
    for size in range(1, len(graph) + 1):
        for nodes in combinations(graph, size):
            sub = graph.subgraph(nodes)
            if nx.is_connected(sub):
                expected = max(expected, retained_payoff(
                    graph, sub.edges, nodes, prizes, "cost"
                ))
    edges, nodes = _strong_prune_tree(graph, prizes, "cost")
    assert retained_payoff(graph, edges, nodes, prizes, "cost") == expected
    if nodes:
        if edges:
            assert nx.is_tree(graph.edge_subgraph(edges))
        assert len(edges) == len(nodes) - 1
    selected = graph.subgraph(nodes)
    again_edges, again_nodes = _strong_prune_tree(selected, prizes, "cost")
    assert retained_payoff(graph, again_edges, again_nodes, prizes, "cost") == expected


def test_interior_winner_with_mixed_labels_and_outside_prize():
    labels = ["end", 1, ("middle",), "other end"]
    graph = nx.path_graph(labels)
    nx.set_edge_attributes(graph, 100, "weight")
    graph[1][("middle",)]["weight"] = 1
    prizes = {1: 10, ("middle",): 10, "not in tree": 1000}
    edges, nodes = _strong_prune_tree(graph, prizes)
    assert set(nodes) == {1, ("middle",)}
    assert retained_payoff(graph, edges, nodes, prizes) == 19


def test_negative_edge_can_pay_for_negative_prize():
    graph = nx.Graph()
    graph.add_edge("a", "b", weight=-5)
    prizes = {"a": -2}
    edges, nodes = _strong_prune_tree(graph, prizes)
    assert retained_payoff(graph, edges, nodes, prizes) == 3


def test_empty_singleton_and_zero_ties():
    graph = nx.empty_graph(2)
    assert _strong_prune_tree(graph, {}) == ([], [])
    assert _strong_prune_tree(graph, {1: 3}) == ([], [1])
    assert _strong_prune_tree(nx.Graph(), {}) == ([], [])
    # An empty improvement must not launch Dijkstra with no sources next round.
    graph.add_edge(0, 1, weight=1)
    assert refine_pcstp_tree(graph, [(0, 1)], [0, 1], {}) == ([], [], 0)


def test_long_path_uses_iterative_traversal_and_recovery():
    graph = nx.path_graph(5000)
    prizes = {0: 5000, 4999: 5000}
    edges, nodes = _strong_prune_tree(graph, prizes)
    assert len(edges) == 4999 and len(nodes) == 5000
    assert retained_payoff(graph, edges, nodes, prizes) == 5001


def test_insertion_shares_a_zero_cost_prefix_and_excludes_cost_ties():
    graph = nx.Graph()
    graph.add_weighted_edges_from([
        ("r", 1, 0), (1, 2, 1), (2, "a", 1), (2, "b", 1), (1, "c", 3)
    ], weight="cost")
    selected = {"r"}
    _insert_prizes(graph, selected, {"a": 3, "b": 3, "c": 3}, "cost")
    assert selected == {"r", 1, 2, "a", "b"}


def test_insertion_uses_parallel_edge_costs():
    graph = nx.MultiGraph()
    graph.add_weighted_edges_from([(0, 1, 9), (0, 1, 2), (0, 2, 4)], weight="cost")
    selected = {0}
    _insert_prizes(graph, selected, {1: 3, 2: 3}, "cost")
    assert selected == {0, 1}


@pytest.mark.parametrize("seed", range(20))
def test_refinement_never_worsens_a_feasible_tree(seed):
    rng = random.Random(seed)
    graph = nx.complete_graph(7)
    for u, v in graph.edges:
        graph[u][v]["weight"] = rng.randint(0, 10)
    prizes = {v: rng.randint(0, 10) for v in graph}
    initial = nx.minimum_spanning_tree(graph.subgraph(range(4)))
    assert _pruning_forest(graph, set(initial), "weight") == dict(initial.adj)
    before = retained_payoff(graph, initial.edges, initial.nodes, prizes)
    edges, nodes, objective = refine_pcstp_tree(
        graph, list(initial.edges), list(initial), prizes
    )
    after = retained_payoff(graph, edges, nodes, prizes)
    assert after >= before
    assert objective == sum(prizes.values()) - after
    if edges:
        assert nx.is_tree(graph.edge_subgraph(edges))
    else:
        assert len(nodes) <= 1
