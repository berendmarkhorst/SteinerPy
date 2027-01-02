"""Original-edge starts for native cut and budget models."""

import math

import highspy as hp
import networkx as nx
import pytest

from steinerpy import (
    DirectedSteinerProblem,
    HopConstrainedSteinerProblem,
    Problem,
    RectilinearSteinerProblem,
    SteinerProblem,
    _warm_start,
    dual_ascent,
    objects,
)
from . import test_budget_forest

solver = test_budget_forest.solver


def routes():
    graph = nx.DiGraph()
    graph.add_weighted_edges_from(
        [(0, 2, 7), (0, 1, 1), (1, 2, 2), (2, 0, 1)], weight="cost"
    )
    return graph


@pytest.mark.parametrize("lp_rounds", [0, 4])
def test_seed_preserves_arc_direction_and_can_be_improved(
    solver, monkeypatch, lp_rounds
):
    monkeypatch.setenv("STEINERPY_LP_CUT_ROUNDS", str(lp_rounds))
    seed = _warm_start.apply_start
    hints = {}

    def record(model, backend, assignments):
        values = list(assignments)
        for var, value in values:
            name = var.name if backend == "highs" else var.VarName
            hints[name] = value
        assert seed(model, backend, values)

    monkeypatch.setattr(_warm_start, "apply_start", record)
    problem = Problem(routes(), root=0, terminals=[2], weight="cost")
    answer = problem.get_solution(warm_start=iter([(0, 2)]), solver=solver)
    assert {name for name, value in hints.items() if value} == {
        "x[(0, 2)]",
        "y1[(0, 2)]",
        "y2[0,(0, 2)]",
        "z[0,0]",
    }
    assert hints["x[(2, 0)]"] == 0
    assert answer.objective == 3 and answer.gap == 0
    assert set(answer.edges) == {(0, 1), (1, 2)}


@pytest.mark.parametrize("budget", [None, 8])
def test_highs_start_survives_objective_and_cut_updates(monkeypatch, budget):
    monkeypatch.setenv("STEINERPY_LP_CUT_ROUNDS", "0")
    solve = hp.Highs.run
    before_mip = []

    def check(model):
        assert any(model.getLp().col_cost_)
        start = model.getSolution()
        assert start.value_valid
        before_mip.append(start.col_value[:4])
        return solve(model)

    monkeypatch.setattr(hp.Highs, "run", check)
    graph = routes()
    problem = DirectedSteinerProblem(graph, 0, [2], weight="cost", budget=budget)
    problem.get_solution(warm_start=[(0, 2)])
    assert before_mip
    assert all(
        values == [int(e == (0, 2)) for e in graph.edges] for values in before_mip
    )


def test_new_costs_and_zero_limit_do_not_change_next_solve():
    graph = routes()
    problem = DirectedSteinerProblem(graph, 0, [2], weight="cost")
    previous = problem.get_solution()
    graph[0][1]["cost"] = 20
    interrupted = problem.get_solution(time_limit=0, warm_start=previous)
    assert interrupted.objective == 22 and math.isinf(interrupted.gap)
    assert set(interrupted.edges) == set(previous.edges)
    assert previous.objective == 3
    with pytest.raises(RuntimeError, match="before finding"):
        problem.get_solution(time_limit=0)
    assert problem.get_solution(warm_start=previous).objective == 7


@pytest.mark.parametrize(
    "edges",
    [[], [(2, 0)], [(0, 1)], [(1, 0), (0, 2)], [(0, 2, 7)], ["02"]],
)
def test_invalid_start_rejected_before_timeout(edges):
    problem = DirectedSteinerProblem(routes(), 0, [2])
    with pytest.raises(ValueError, match="warm_start"):
        problem.get_solution(time_limit=0, warm_start=edges)


def test_constrained_start_checked_before_pruning():
    graph = routes()
    start = [(0, 1), (1, 2)]
    with pytest.raises(ValueError, match="hop_limit"):
        HopConstrainedSteinerProblem(graph, 0, [2], 1).get_solution(warm_start=start)
    with pytest.raises(ValueError, match="forbidden"):
        HopConstrainedSteinerProblem(graph, 0, [1, 2], 2).get_solution(warm_start=start)
    with pytest.raises(ValueError, match="max_degree"):
        DirectedSteinerProblem(graph, 0, [2], max_degree=1).get_solution(
            warm_start=[(0, 2), (0, 1)]
        )
    with pytest.raises(TypeError, match="exact"):
        DirectedSteinerProblem(graph, 0, [2]).get_solution(
            exact=False, warm_start=start
        )


def test_preprocessed_start_preserves_original_edges_and_problem(solver):
    graph = nx.Graph()
    graph.add_weighted_edges_from([(0, 1, 1), (1, 2, 1), (0, 2, 8)])
    problem = SteinerProblem(graph, [[0, 2]])
    assert not problem.graph.has_edge(0, 2)
    start = [(2, 0), (0, 2)]
    answer = problem.get_solution(time_limit=0, warm_start=start, solver=solver)
    assert answer.edges == [(0, 2)] and answer.objective == 8
    assert not answer.was_preprocessed and math.isinf(answer.gap)
    exact = problem.get_solution(warm_start=start, solver=solver)
    assert exact.objective == 2 and exact.gap == 0
    assert not exact.was_preprocessed
    assert problem.get_solution().was_preprocessed
    with pytest.raises(ValueError, match="warm_start"):
        problem.get_solution(warm_start=[])


def test_rectilinear_grid_start():
    problem = RectilinearSteinerProblem([(0, 0), (1, 0), (0, 1)])
    segments = [((0, 0), (1, 0)), ((0, 1), (0, 0))]
    result = problem.get_solution(warm_start=segments, time_limit=0)
    assert result.objective == 2 and math.isinf(result.gap)
    assert set(map(frozenset, result.segments)) == set(map(frozenset, segments))


def test_forest_shared_coverage_and_original_budget(solver):
    graph = nx.path_graph(3)
    problem = SteinerProblem(graph, [[0, 1], [0, 2]], budget=1)
    result = problem.get_solution(warm_start=[(1, 0)], time_limit=0, solver=solver)
    assert result.objective == result.connected_terminals == 3
    assert result.total_terminals == 4 and result.penalties == {"group_1_2": 1}
    assert math.isinf(result.gap)
    improved = problem.get_solution(warm_start=[], solver=solver)
    assert improved.objective == 3 and improved.gap == 0
    with pytest.raises(ValueError, match="budget"):
        problem.get_solution(warm_start=graph.edges)
    forest = SteinerProblem(graph, [[0, 1], [0, 2]], preprocess=False)
    assert forest.get_solution(warm_start=graph.edges, solver=solver).objective == 2


def test_budget_proof_cannot_contradict_start(monkeypatch):
    problem = SteinerProblem(nx.path_graph(2), [[0, 1]], budget=1, preprocess=False)
    monkeypatch.setattr(
        objects, "run_budget_model", lambda *a, **k: (0, 0.1, 1, [], {}, "optimal")
    )
    with pytest.raises(RuntimeError, match="contradicts"):
        problem.get_solution(warm_start=[(0, 1)])


@pytest.mark.parametrize(
    "start,incumbent,expected",
    [
        ([(0, 2)], [(0, 1), (1, 2)], 3),
        ([(0, 1), (1, 2)], [(0, 2)], 3),
        ([(0, 2)], [(0, 1)], 7),
        ([(0, 2)], [], 7),
    ],
)
def test_incomplete_keeps_best_checked_cost(monkeypatch, start, incumbent, expected):
    graph = routes()
    cost = sum(graph.edges[e]["cost"] for e in incumbent) if incumbent else math.inf
    monkeypatch.setattr(
        objects, "run_model", lambda *a, **k: (0, 0.1, cost, incumbent, "incomplete")
    )
    problem = DirectedSteinerProblem(graph, 0, [2], weight="cost")
    answer = problem.get_solution(warm_start=start)
    assert answer.objective == expected and math.isinf(answer.gap)


def test_incomplete_cannot_replace_start_with_infeasible_shortcut(monkeypatch):
    problem = HopConstrainedSteinerProblem(routes(), 0, [2], 1, weight="cost")
    monkeypatch.setattr(
        objects,
        "run_model",
        lambda *a, **k: (0, 0.1, 3, [(0, 1), (1, 2)], "incomplete"),
    )
    answer = problem.get_solution(warm_start=[(0, 2)])
    assert answer.edges == [(0, 2)] and math.isinf(answer.gap)


@pytest.mark.parametrize("better_start", [True, False])
def test_incomplete_retains_independent_dual_bound(monkeypatch, better_start):
    problem = DirectedSteinerProblem(routes(), 0, [2], weight="cost")
    ascent = dual_ascent.dual_ascent(problem)
    ascent.lower_bound = 1
    start = [(0, 2)]
    if better_start:
        ascent.primal_edges, ascent.upper_bound = start, 7
        start = [(0, 1), (1, 2)]
    monkeypatch.setattr(dual_ascent, "dual_ascent", lambda *a: ascent)
    monkeypatch.setattr(
        objects,
        "run_model",
        lambda *a, **k: (math.inf, 0.1, math.inf, [], "incomplete"),
    )
    answer = problem.get_solution(warm_start=start, dual_ascent=True)
    assert answer.objective == 3 and answer.gap == pytest.approx(2 / 3)
