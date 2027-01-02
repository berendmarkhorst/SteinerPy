"""Round-trip starts through the public wrappers and legacy objective conventions."""

import math

import highspy as hp
import networkx as nx
import pytest

from steinerpy import (
    BudgetSolution,
    DirectedPrizeCollectingProblem,
    MaxWeightConnectedSubgraph,
    PrizeCollectingProblem,
    PrizeCollectingSolution,
    Problem,
    Solution,
    mathematical_model as mm,
)
from . import test_budget_forest
from .test_directed_pc import brute_directed_pcstp
from .test_feasible_solve import KINDS, problem_for
from .test_pc_transform import brute_mwcsp, brute_pcstp

solver = test_budget_forest.solver


@pytest.mark.parametrize("kind", KINDS)
def test_reuse_previous_solution(kind, solver):
    p = problem_for(kind)
    cold = p.get_solution(solver=solver)
    fallback = p.get_solution(warm_start=cold, solver=solver, time_limit=0)
    warm = p.get_solution(warm_start=cold, solver=solver)
    assert type(warm) is type(fallback) is type(cold)
    assert warm.objective == fallback.objective == cold.objective
    assert warm.gap == cold.gap == 0
    assert math.isinf(fallback.gap)
    with pytest.raises(TypeError, match="exact"):
        p.get_solution(warm_start=cold, exact=False)


@pytest.mark.parametrize("root", [None, 0])
def test_directed_prize_oracle(solver, root):
    graph = nx.DiGraph()
    graph.add_weighted_edges_from([(0, 1, 3), (1, 2, 1), (2, 1, 9), (0, 2, 6)])
    prizes = {0: 2, 1: 4, 2: 5}
    p = DirectedPrizeCollectingProblem(graph, prizes, root=root)
    result = p.get_solution(solver=solver, warm_start=[(0, 2)])
    assert isinstance(result, PrizeCollectingSolution)
    assert result.objective == brute_directed_pcstp(graph, prizes, root)
    assert (
        result.objective == result.edge_cost + sum(prizes.values()) - result.total_prize
    )
    assert result.gap == 0
    with pytest.raises(ValueError, match="warm_start"):
        p.get_solution(warm_start=nx.Graph([(0, 1)]))


def test_classic_prizes_allow_empty_start_and_deleted_edge(solver):
    graph = nx.Graph()
    graph.add_weighted_edges_from([(0, 1, 0), (1, 2, 1), (0, 2, 10)])
    prizes = {0: 4, 2: 3}
    p = PrizeCollectingProblem(
        graph, [[0]], prizes, penalty_cost=0, pc_reduce=True, contract_zero_cost=True
    )
    assert not p.graph.has_edge(0, 2)
    result = p.get_solution(pc_transform=True, warm_start=[(2, 0)], time_limit=0)
    assert result.objective == result.edge_cost == 10 and result.total_prize == 7
    answer = p.get_solution(pc_transform=True, solver=solver, warm_start=[])
    assert answer.objective == brute_pcstp(graph, prizes) and answer.gap == 0
    assert answer.total_prize == 7 and answer.edge_cost == 1
    assert not answer.was_preprocessed


@pytest.mark.parametrize("weights", [{0: -4, 1: -3, 2: -1}, {0: 5, 1: -1, 2: 4}])
def test_transformed_max_weight_keeps_signed_objective(weights, solver):
    graph = nx.path_graph(3)
    p = MaxWeightConnectedSubgraph(graph, weights, pc_transform=True)
    start = nx.empty_graph([0])
    assert p.get_solution(warm_start=start, time_limit=0).objective == weights[0]
    answer = p.get_solution(solver=solver, warm_start=start)
    assert answer.objective == brute_mwcsp(graph, weights)
    assert answer.edge_cost == 0 and answer.gap == 0


def test_native_legacy_penalty_and_signed_transform_are_distinct(solver):
    p = MaxWeightConnectedSubgraph(nx.path_graph(3), {0: 2, 1: -5, 2: 4})
    native = p.get_solution(warm_start=[(0, 1), (1, 2)], time_limit=0)
    assert native.objective == -4 and native.total_prize == 6 and native.edge_cost == 2
    signed = p.get_solution(warm_start=native, pc_transform=True, time_limit=0)
    assert signed.objective == 1 and signed.edge_cost == 0
    assert (
        p.get_solution(solver=solver, warm_start=native).objective == native.objective
    )


def test_penalty_forest_uses_requested_solver_and_can_improve(solver, monkeypatch):
    graph = nx.Graph()
    graph.add_weighted_edges_from(
        [(0, 1, 1), (1, 2, 1), (0, 2, 9), (3, 4, 1)], weight="cost"
    )
    problem = Problem(
        graph,
        variant="prize_collecting",
        terminals=[[0, 2], [3, 4]],
        node_prizes={0: 2, 1: 5, 2: 4, 3: 1, 4: 2},
        penalty_cost=5,
        penalty_budget=0,
        weight="cost",
        max_degree=2,
    )
    start = [(2, 0), (3, 4)]
    outcome = getattr(mm, f"_{solver}_outcome")
    runs = []

    def check_backend(model, *args):
        if solver == "gurobi" and runs:
            assert model.getVarByName("x[(0, 2)]").Start == 1
            assert model.getVarByName("x[(0, 1)]").Start == 0
            assert model.getVarByName("node[1]").Start == 0
            assert model.getVarByName("penalty[0,2]").Obj == 5
            assert model.Params.Threads == 1
        runs.append(outcome(model, *args))
        return runs[-1]

    monkeypatch.setattr(mm, f"_{solver}_outcome", check_backend)
    threads = 1 if solver == "gurobi" else None
    for seed in (None, start):
        result = problem.get_solution(solver=solver, threads=threads, warm_start=seed)
        assert result.objective == -11 and result.gap == 0
        assert result.edge_cost == 3 and result.total_prize == 14
        assert result.penalties == {}
    assert runs == [("optimal", True), ("optimal", True)]


def test_penalty_prizes_need_a_path_to_a_root(solver):
    graph = nx.Graph()
    graph.add_weighted_edges_from(
        [(0, 1, 2), (1, 2, 100), (2, 3, 1), (3, 4, 1), (4, 2, 1)]
    )
    graph.add_node(5)
    problem = PrizeCollectingProblem(graph, [[0]], dict.fromkeys(graph, 5))
    cold = problem.get_solution(solver=solver)
    assert cold.objective == -8 and cold.gap == 0
    assert set(cold.selected_nodes) == {0, 1}
    for limit in (0, 10):
        reused = problem.get_solution(solver=solver, warm_start=cold, time_limit=limit)
        assert reused.objective == cold.objective
        assert set(reused.selected_nodes) == {0, 1}


def test_penalty_missing_incumbent_retains_repriced_start(solver, monkeypatch):
    graph = nx.path_graph(3)
    problem = PrizeCollectingProblem(graph, [[0, 2]], {1: 5}, penalty_cost=10)
    previous = problem.get_solution(solver=solver)
    graph[0][1]["weight"] = 4
    monkeypatch.setattr(mm, f"_{solver}_outcome", lambda *args: ("incomplete", False))
    result = problem.get_solution(solver=solver, warm_start=previous)
    assert result.objective == 0 and result.edge_cost == result.total_prize == 5
    assert math.isinf(result.gap)
    with pytest.raises(RuntimeError, match="before finding"):
        problem.get_solution(solver=solver)


def test_budgeted_signed_weight_ignores_edge_attributes_and_checks_node_budget(solver):
    graph = nx.path_graph(3)
    nx.set_edge_attributes(graph, "not a cost", "weight")
    p = Problem(
        graph,
        variant="budgeted_max_weight_connected",
        root=0,
        node_weights={0: -2, 1: 4, 2: 7},
        node_costs={1: 1, 2: 2},
        node_budget=1,
    )
    with pytest.raises(ValueError, match="node_budget"):
        p.get_solution(warm_start=graph)
    assert p.get_solution(warm_start=[], time_limit=0).objective == -2
    result = p.get_solution(solver=solver, warm_start=[])
    assert result.objective == 2 and result.gap == 0


def test_group_singleton_and_group_budget_count_only_original_choices():
    graph = nx.path_graph(3)
    p = Problem(graph, groups=[[0, 1], [1, 2]])
    single = p.get_solution()
    assert single.edges == [] and single.selected_nodes == [1]
    assert p.get_solution(warm_start=single, time_limit=0).objective == 0
    directed = Problem(graph.to_directed(), root=0, groups=[[1], [2]], budget=1)
    result = directed.get_solution(warm_start=[(0, 1)], time_limit=0)
    assert isinstance(result, BudgetSolution)
    assert result.connected_terminals == result.objective == 1
    assert result.total_terminals == 2 and result.penalties == {"group_1": 1}


def test_node_cost_defaults_and_repricing_previous_selection():
    graph = nx.path_graph(3)
    previous = Solution(0, 0, 999, [(0, 2)], [(0, 1), (1, 2)], True)
    for opts, expected in [
        (dict(variant="node_weighted", node_weights={1: 7}), 7),
        (dict(node_costs={1: 7}), 9),
        (dict(node_costs={0: 7}), 9),
    ]:
        p = Problem(graph, terminals=[0, 2], **opts)
        assert p.get_solution(warm_start=previous, time_limit=0).objective == expected
        assert p.get_solution(warm_start=previous).objective == expected
    assert all(not data for _, _, data in graph.edges(data=True))


def test_backend_rejection_does_not_invalidate_fallback(monkeypatch):
    p = problem_for("penalty")
    start = p.get_solution()
    monkeypatch.setattr(hp.Highs, "setSolution", lambda *_: hp.HighsStatus.kError)
    monkeypatch.setattr(hp.Highs, "run", lambda *_: hp.HighsStatus.kWarning)
    with pytest.warns(RuntimeWarning, match="rejected"):
        result = p.get_solution(warm_start=start)
    assert result.objective == start.objective and math.isinf(result.gap)


def test_tuple_labels_and_redundant_arcs_only_use_supplied_paths():
    root, a, b, t = [(i, "node") for i in range(4)]
    graph = nx.DiGraph()
    graph.add_weighted_edges_from(
        [(root, a, 2), (a, b, 3), (b, a, 0), (a, t, 5), (root, t, 1)]
    )
    start = graph.copy()
    start.remove_edge(root, t)
    p = Problem(graph, root=root, terminals=[t])
    answer = p.get_solution(warm_start=start, time_limit=0)
    assert answer.edges == [(root, a), (a, t)]
    assert answer.objective == 7 and start.number_of_edges() == 4
    with pytest.raises(TypeError, match="warm_start"):
        p.get_solution(warm_start="invalid")
    with pytest.raises(ValueError, match="unknown node"):
        p.get_solution(warm_start=nx.empty_graph(["unknown"], create_using=nx.DiGraph))


def test_resource_quota_preserves_required_cycle():
    graph = nx.cycle_graph(3)
    nx.set_edge_attributes(graph, 1, "quota")
    p = Problem(graph, terminals=[0, 1], edge_limits={"quota": (3, None)})
    with pytest.raises(ValueError, match="limits"):
        p.get_solution(warm_start=[(0, 1)])
    answer = p.get_solution(warm_start=graph, time_limit=0)
    assert len(answer.edges) == answer.objective == 3


@pytest.mark.parametrize("groups", [[[0, 1, 2]], [[0, 1], [1, 2]], [[1]]])
def test_shared_and_internal_terminal_cost_is_paid_once(groups, solver):
    p = Problem(
        nx.path_graph(3), variant="node_weighted", node_weights={1: 3}, terminals=groups
    )
    previous = p.get_solution(solver=solver)
    result = p.get_solution(solver=solver, warm_start=previous)
    assert previous.objective == result.objective == 3
    assert previous.gap == result.gap == 0


@pytest.mark.parametrize("root", [None, 0])
def test_zero_cost_prize_arcs_return_an_arborescence(root, solver):
    graph = nx.complete_graph(4, create_using=nx.DiGraph)
    nx.set_edge_attributes(graph, 0, "weight")
    p = DirectedPrizeCollectingProblem(graph, dict.fromkeys(graph, 1), root=root)
    for limit in (0, 5):
        result = p.get_solution(solver=solver, warm_start=graph, time_limit=limit)
        assert result.objective == 0
        assert nx.is_arborescence(nx.DiGraph(result.edges))
