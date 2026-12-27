"""Zero quotients preserve exact costs and recover only used original edges."""

import itertools
import math
import random

import networkx as nx
import pytest

from steinerpy import PartialTerminalSteinerProblem, Problem, SteinerProblem
from steinerpy.graph_reducer import (
    OrderedSet,
    ReductionTracker,
    _contract_zero_components,
    map_solution_to_original,
    preprocess_graph,
)


def _connected(edges, terminals):
    parent = {v: v for edge in edges for v in edge}
    parent.update((t, t) for t in terminals)

    def find(v):
        while parent[v] != v:
            v = parent[v]
        return v

    for u, v in edges:
        parent[find(u)] = find(v)
    return len({find(t) for t in terminals}) <= 1


def _optimum(graph, terminals, weight="weight"):
    """Exhaust every edge subset, independently of all Steiner algorithms."""
    edges = list(graph.edges())
    best = math.inf
    for size in range(len(edges) + 1):
        for selected in itertools.combinations(edges, size):
            cost = sum(graph[u][v].get(weight, 1) for u, v in selected)
            if cost < best and _connected(selected, terminals):
                best = cost
    return best


def _check(graph, terminals, solution, optimum, weight="weight"):
    assert solution.gap == pytest.approx(0)
    assert solution.objective == pytest.approx(optimum)
    assert len(solution.edges) == len({frozenset(e) for e in solution.edges})
    assert all(u != v and graph.has_edge(u, v) for u, v in solution.edges)
    assert _connected(solution.edges, terminals)
    assert sum(graph[u][v].get(weight, 1) for u, v in solution.edges) == pytest.approx(optimum)
    if solution.edges:
        assert nx.is_tree(nx.Graph(solution.edges))


def test_quotient_parallel_witness_and_original_edge_metadata():
    graph = nx.Graph()
    graph.add_weighted_edges_from([(0, 1, 0), (2, 3, 0), (0, 2, 10), (1, 3, 2)])
    graph[1][3].update(edge_type="contracted", edge_id="stale_input_metadata")
    graph.add_edge(1, 1, weight=0)
    graph.add_edge(2, 2, weight=8)
    terminals = OrderedSet([0, 2])
    tracker = ReductionTracker()

    quotient = _contract_zero_components(graph, terminals, "weight", tracker)

    assert list(quotient.edges()) == [(0, 2)]
    assert quotient[0][2]["weight"] == 2
    assert quotient[0][2]["edge_type"] == "original"
    assert "edge_id" not in quotient[0][2]
    recovered = map_solution_to_original([(2, 0)], tracker, quotient)
    assert {frozenset(e) for e in recovered} == {
        frozenset((0, 1)), frozenset((1, 3)), frozenset((2, 3))
    }
    assert graph.number_of_nodes() == 4  # caller's graph remains intact


def test_fixed_synthetic_edge_expands_before_zero_recovery():
    graph = nx.Graph()
    graph.add_nodes_from([2, 0, 1, 3, 4])
    graph.add_weighted_edges_from([(0, 1, 0), (1, 2, 1), (2, 3, 1), (3, 4, 0)])
    problem = SteinerProblem(graph, [[0, 4]], contract_zero_cost=True, heavy=False)

    assert any(edge_id is not None for _, _, edge_id in problem.reduction_tracker.fixed_edges)
    _check(graph, [0, 4], problem.get_solution(), 2)


def test_optional_components_and_unused_zero_branches_stay_absent():
    graph = nx.Graph()
    graph.add_weighted_edges_from([
        ("a", "b", 0), ("b", "c", 0), ("c", "d", 0),
        ("s", "b", 1), ("c", "t", 1), ("x", "y", 0),
    ])
    terminals = OrderedSet(["s", "t"])
    tracker = ReductionTracker()
    quotient = _contract_zero_components(graph, terminals, "weight", tracker)

    assert terminals == {"s", "t"}
    assert not tracker.added_terminals
    assert not tracker.fixed_edges
    recovered = map_solution_to_original([("s", "a"), ("a", "t")], tracker, quotient)
    assert {frozenset(e) for e in recovered} == {
        frozenset(("s", "b")), frozenset(("b", "c")), frozenset(("c", "t"))
    }


def test_all_terminals_in_one_component_recover_a_zero_tree():
    graph = nx.Graph()
    graph.add_weighted_edges_from([(0, 1, 0), (1, 2, 0), (1, 3, 0), (8, 9, 0)])
    problem = SteinerProblem(graph, [[0, 2]], contract_zero_cost=True, heavy=False)

    assert len(problem.terminal_groups[0]) == 1
    solution = problem.get_solution()
    assert solution.selected_edges == []
    _check(graph, [0, 2], solution, 0)
    assert {frozenset(e) for e in solution.edges} == {frozenset((0, 1)), frozenset((1, 2))}


def test_custom_cost_missing_cost_and_exact_zero_only():
    graph = nx.Graph()
    graph.add_edge("s", 1, cost=0, weight=100)
    graph.add_edge(1, (2,), cost=1e-12, weight=0)
    graph.add_edge((2,), "t")  # missing custom weight defaults to one
    tracker = ReductionTracker()
    quotient = _contract_zero_components(graph, OrderedSet(["s", "t"]), "cost", tracker)
    assert quotient["s"][(2,)]["cost"] == 1e-12
    assert tracker.zero_representatives == {"s": "s", 1: "s"}
    problem = Problem(graph, terminals=["s", "t"], weight="cost", contract_zero_cost=True)
    _check(graph, ["s", "t"], problem.get_solution(), 1 + 1e-12, weight="cost")


@pytest.mark.parametrize("options", [
    {"preprocess": False}, {"budget": 4}, {"max_degree": 3}, {"hop_limit": 3},
])
def test_ineligible_options_do_not_contract_zero_components(options):
    graph = nx.complete_graph(4)
    nx.set_edge_attributes(graph, 1, "weight")
    graph[0][1]["weight"] = 0
    problem = SteinerProblem(graph, [[0, 2]], contract_zero_cost=True, **options)
    assert problem.reduction_tracker.zero_components == {}


def test_default_forest_enumeration_and_transformed_scopes_excluded():
    graph = nx.complete_graph(4)
    nx.set_edge_attributes(graph, 1, "weight")
    graph[0][1]["weight"] = 0
    assert not SteinerProblem(graph, [[0, 2]]).reduction_tracker.zero_components
    forest = SteinerProblem(graph, [[0, 2], [1, 3]], contract_zero_cost=True)
    assert not forest.reduction_tracker.zero_components
    _, tracker = preprocess_graph(graph, [[0, 2]], contract_zero_cost=True, enumeration_safe=True)
    assert not tracker.zero_components
    with pytest.raises(ValueError, match="strictly positive"):
        SteinerProblem(graph, [[0, 2]], contract_zero_cost=True, enumeration_safe=True)
    with pytest.raises(TypeError, match="Unsupported option"):
        Problem(graph, groups=[[0, 1], [2, 3]], contract_zero_cost=True)
    partial = PartialTerminalSteinerProblem(
        graph, [[0, 2, 3]], partial_terminals=[3], contract_zero_cost=True)
    assert not partial.reduction_tracker.zero_components


def test_disconnected_terminal_components_remain_infeasible():
    graph = nx.Graph()
    graph.add_weighted_edges_from([(0, 1, 0), (2, 3, 0)])
    problem = SteinerProblem(graph, [[0, 3]], contract_zero_cost=True)
    assert len(problem.terminal_groups[0]) == 2
    with pytest.raises(RuntimeError, match="infeasible"):
        problem.get_solution()


@pytest.mark.parametrize("options", [{}, {"dual_ascent": True}, {"da_reduce": True}])
def test_zero_recovery_composes_with_cut_solver_and_ascent(monkeypatch, options):
    monkeypatch.setenv("STEINERPY_DW_MAX_TERMINALS", "0")
    graph = nx.Graph()
    graph.add_weighted_edges_from([
        (0, 1, 0), (0, 2, 2), (1, 3, 3), (0, 4, 4),
        (2, 3, 8), (3, 4, 8), (2, 4, 8),
    ])
    problem = SteinerProblem(graph, [[2, 3, 4]], contract_zero_cost=True,
                             heavy=False, contract_terminals=False, **options)
    _check(graph, [2, 3, 4], problem.get_solution(), _optimum(graph, [2, 3, 4]))


@pytest.mark.parametrize("seed", range(24))
def test_zero_graphs_match_exhaustive_oracle(seed):
    rng = random.Random(seed)
    graph = nx.path_graph(6)
    remaining = [(u, v) for u in graph for v in graph if u < v and not graph.has_edge(u, v)]
    graph.add_edges_from(rng.sample(remaining, 4))
    for u, v in graph.edges():
        graph[u][v]["weight"] = rng.randrange(4)
    graph[0][1]["weight"] = 0
    terminals = rng.sample(list(graph), 2 + seed % 3)
    optimum = _optimum(graph, terminals)
    problem = SteinerProblem(graph, [terminals], contract_zero_cost=True,
                             heavy=bool(seed % 2), contract_terminals=bool(seed % 3))
    _check(graph, terminals, problem.get_solution(), optimum)
