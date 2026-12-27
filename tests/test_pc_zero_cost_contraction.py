"""Prize-safe zero quotients recover feasible trees in the original graph."""

import random

import networkx as nx
import pytest

from steinerpy import PrizeCollectingProblem, Problem, MaxWeightConnectedSubgraph
from tests.test_pc_transform import brute_pcstp


def check_solution(graph, prizes, solution, weight="weight"):
    selected = nx.Graph()
    selected.add_nodes_from(solution.selected_nodes)
    selected.add_edges_from(solution.edges)
    assert set(selected) == set(solution.selected_nodes)
    assert not selected or nx.is_tree(selected)
    assert all(graph.has_edge(*e) for e in solution.edges)
    assert len(solution.edges) == len({frozenset(e) for e in solution.edges})
    cost = sum(graph[u][v].get(weight, 1) for u, v in solution.edges)
    prize = sum(prizes.get(v, 0) for v in selected)
    assert solution.edge_cost == pytest.approx(cost)
    assert solution.total_prize == pytest.approx(prize)
    assert solution.objective == pytest.approx(cost + sum(prizes.values()) - prize)


@pytest.mark.parametrize("exact", [False, True])
@pytest.mark.parametrize("pc_reduce", [False, True, "pcd+trd+nodes"])
def test_quotient_aggregates_prizes_and_restores_cheapest_edge(exact, pc_reduce):
    graph = nx.Graph()
    graph.add_weighted_edges_from([
        ("a", "b", 0), ("b", "c", 0), ("c", "a", 0),
        ("d", "e", 0), ("a", "d", 8), ("c", "e", 1),
        ("x", "y", 0), ("e", "x", 100),
    ])
    graph["c"]["e"].update(edge_type="contracted", edge_id="input")
    prizes = {"a": 2, "b": 3, "e": 5, "x": 1}
    problem = Problem(
        graph, variant="prize_collecting", terminals=["a"],
        node_prizes=prizes, penalty_cost=0, pc_transform=True,
        contract_zero_cost=True, pc_reduce=pc_reduce,
    )
    ctx = problem.implementation._build_pc_transform()
    assert len(ctx._orig_graph) == 3
    assert ctx.node_prizes == {"a": 5, "d": 5, "x": 1}
    solution = problem.get_solution(exact=exact)
    check_solution(graph, prizes, solution)
    assert solution.objective == 2
    assert set(solution.selected_nodes) == {"a", "b", "c", "d", "e"}
    assert frozenset(("c", "e")) in {frozenset(e) for e in solution.edges}
    assert solution.was_preprocessed
    assert graph.number_of_nodes() == 7
    assert graph["c"]["e"]["edge_id"] == "input"
    assert prizes == {"a": 2, "b": 3, "e": 5, "x": 1}


@pytest.mark.parametrize("exact", [False, True])
@pytest.mark.parametrize("prizes", [{0: 2, 2: 3}, {}])
def test_single_quotient_vertex_and_empty_selection(exact, prizes):
    graph = nx.path_graph(4)
    nx.set_edge_attributes(graph, 0, "weight")
    problem = PrizeCollectingProblem(
        graph, [[0]], prizes, penalty_cost=0, contract_zero_cost=True,
    )
    solution = problem.get_solution(pc_transform=True, exact=exact)
    check_solution(graph, prizes, solution)
    assert solution.objective == 0
    assert not solution.selected_edges
    assert set(solution.selected_nodes) == (set(graph) if prizes else set())
    assert bool(solution.edges) == bool(prizes)


@pytest.mark.parametrize("exact", [False, True])
def test_single_selected_component_leaves_other_zero_components_absent(exact):
    graph = nx.Graph()
    graph.add_weighted_edges_from([(0, 1, 0), (1, 2, 100), (2, 3, 0)])
    prizes = {0: 2, 1: 3, 2: 1}
    problem = PrizeCollectingProblem(
        graph, [[2]], prizes, penalty_cost=0, contract_zero_cost=True,
    )
    solution = problem.get_solution(pc_transform=True, exact=exact)
    check_solution(graph, prizes, solution)
    assert solution.objective == 1
    assert solution.selected_edges == []
    assert set(solution.selected_nodes) == {0, 1}
    assert {frozenset(e) for e in solution.edges} == {frozenset((0, 1))}


def test_disconnected_components_custom_weights_and_mixed_labels():
    graph = nx.Graph()
    graph.add_edge("a", 1, cost=0, weight=100)
    graph.add_edge(1, (2,), cost=1e-12, weight=0)
    graph.add_edge((2,), "b")  # missing custom weight defaults to one
    graph.add_edge("unused", "leaf", cost=0)
    prizes = {"a": 2, 1: 3, (2,): 1, "b": 2, "unused": 1}
    problem = PrizeCollectingProblem(
        graph, [["a"]], prizes, penalty_cost=0, weight="cost", contract_zero_cost=True,
    )
    ctx = problem._build_pc_transform()
    assert ctx._orig_graph["a"][(2,)]["cost"] == 1e-12
    solution = problem.get_solution(pc_transform=True)
    check_solution(graph, prizes, solution, "cost")
    assert solution.objective == pytest.approx(brute_pcstp(graph, prizes, "cost"))
    assert "unused" not in solution.selected_nodes


def test_default_native_and_mwcs_paths_keep_their_graphs():
    graph = nx.path_graph(3)
    nx.set_edge_attributes(graph, 0, "weight")
    prizes = {0: 2, 1: 3, 2: 4}
    plain = PrizeCollectingProblem(graph, [[0, 2]], prizes, penalty_cost=0)
    flagged = PrizeCollectingProblem(
        graph, [[0, 2]], prizes, penalty_cost=0, contract_zero_cost=True,
    )
    assert plain._build_pc_transform().zero_contraction is None
    assert flagged.graph is graph
    assert flagged.get_solution().objective == plain.get_solution().objective
    mwcs = MaxWeightConnectedSubgraph(graph, {0: 2, 1: -10, 2: 4}, contract_zero_cost=True)
    assert mwcs._build_pc_transform().zero_contraction is None


@pytest.mark.parametrize("seed", range(16))
def test_zero_pcst_matches_exhaustive_oracle(seed):
    rng = random.Random(seed)
    graph = nx.gnp_random_graph(6, 0.4, seed=seed)
    graph.add_edge(0, 1)
    for u, v in graph.edges:
        graph[u][v]["weight"] = rng.randrange(5)
    graph[0][1]["weight"] = 0
    prizes = {v: rng.randrange(7) for v in graph}
    problem = PrizeCollectingProblem(
        graph, [[0]], prizes, penalty_cost=0, contract_zero_cost=True,
        pc_reduce=bool(seed % 2),
    )
    optimum = brute_pcstp(graph, prizes)
    for exact in (False, True):
        solution = problem.get_solution(pc_transform=True, exact=exact)
        check_solution(graph, prizes, solution)
        assert solution.objective >= optimum - 1e-8
        assert solution.objective - optimum <= solution.gap * max(1, abs(solution.objective)) + 1e-8
        if exact:
            assert solution.objective == pytest.approx(optimum)
            assert solution.gap == pytest.approx(0)
