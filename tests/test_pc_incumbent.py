"""Exact PCST solves retain the shared heuristic unless their candidate improves it."""

import importlib
import math
from types import SimpleNamespace

import networkx as nx
import pytest

from steinerpy import (
    PrizeCollectingProblem, DirectedPrizeCollectingProblem, MaxWeightConnectedSubgraph,
)
from steinerpy import mathematical_model as mm
from steinerpy.pc_transform import _term_label


@pytest.mark.parametrize("solver", ["highs", "gurobi"])
@pytest.mark.parametrize("outcome", ["missing", "worse", "tied", "better"])
def test_exact_replaces_only_a_strictly_worse_heuristic(monkeypatch, solver, outcome):
    graph = nx.Graph()
    graph.add_weighted_edges_from([("a", "b", 1), ("b", "c", 2), ("a", "c", 2)])
    problem = PrizeCollectingProblem(graph, [["a"]], {"a": 10, "b": 10, "c": 1}, penalty_cost=0)
    ctx = problem._build_pc_transform()
    heuristic = ([("a", "b"), ("b", "c")], ["a", "b", "c"], 3)
    da = importlib.import_module("steinerpy.dual_ascent")
    monkeypatch.setattr(da, "dual_ascent", lambda *a, **k: SimpleNamespace(
        feasible=True, lower_bound=ctx.offset + 1, upper_bound=ctx.offset + 3,
        primal_edges=[],
    ))
    monkeypatch.setattr(da, "reduced_cost_fixing", lambda *a: None)
    monkeypatch.setattr(da, "steiner_cuts", lambda *a: [])
    monkeypatch.setattr(problem, "_pc_primal_candidate", lambda *a: heuristic)
    edges = {
        "missing": [], "worse": [],
        "tied": [("a", "b"), ("a", "c")], "better": [("a", "b")],
    }[outcome]
    objective = {"missing": math.inf, "worse": 11, "tied": 3, "better": 2}[outcome]
    arcs = edges + [("a", _term_label("a"))]
    monkeypatch.setattr(mm, "solve_sap_" + solver, lambda *a, **k: (
        math.inf, 0.01, objective + ctx.offset, arcs, "incomplete",
    ))

    solution = problem.get_solution(pc_transform=True, solver=solver)

    expected = 2 if outcome == "better" else 3
    assert solution.objective == expected
    assert solution.edges == (edges if outcome == "better" else heuristic[0])
    assert solution.gap == pytest.approx((expected - 1) / expected)


@pytest.mark.parametrize("sap_gap", [0, 0.01])
def test_solver_bound_is_translated_from_sap_to_pcst(monkeypatch, sap_gap):
    graph = nx.Graph()
    graph.add_weighted_edges_from([("a", "b", 1), ("b", "c", 2)])
    problem = PrizeCollectingProblem(graph, [["a"]], {"a": 10, "b": 10, "c": 1}, penalty_cost=0)
    ctx = problem._build_pc_transform()
    da = importlib.import_module("steinerpy.dual_ascent")
    monkeypatch.setattr(da, "dual_ascent", lambda *a, **k: SimpleNamespace(
        feasible=False, lower_bound=ctx.offset, upper_bound=math.inf, primal_edges=[],
    ))
    sap_objective = ctx.offset + 2
    monkeypatch.setattr(mm, "solve_sap_highs", lambda *a, **k: (
        sap_gap, 0.01, sap_objective, [("a", "b")], "optimal",
    ))
    solution = problem.get_solution(pc_transform=True)
    assert solution.objective == 2
    assert solution.gap == pytest.approx(sap_objective * sap_gap / 2)


@pytest.mark.parametrize("variant", ["pcst", "pcst_contracted", "directed", "mwcs"])
def test_missing_solver_candidate_preserves_real_heuristic_portfolio(monkeypatch, variant):
    graph = nx.Graph()
    graph.add_weighted_edges_from([(0, 1, 1), (1, 2, 1), (0, 2, 5)])
    prizes = {0: 6, 1: 4, 2: 5}
    if variant == "directed":
        problem = DirectedPrizeCollectingProblem(graph.to_directed(), prizes, root=0)
    elif variant == "mwcs":
        problem = MaxWeightConnectedSubgraph(graph, prizes)
    else:
        if variant == "pcst_contracted":
            graph[0][1]["weight"] = 0
        problem = PrizeCollectingProblem(
            graph, [[0]], prizes, penalty_cost=0,
            contract_zero_cost=variant == "pcst_contracted",
        )
    da = importlib.import_module("steinerpy.dual_ascent")
    real_da = da.dual_ascent

    def unproven(*args, **kwargs):
        result = real_da(*args, **kwargs)
        result.lower_bound -= 1  # valid weaker bound forces the exact solver path
        return result

    monkeypatch.setattr(da, "dual_ascent", unproven)
    monkeypatch.setattr(mm, "solve_sap_highs", lambda *a, **k: (
        math.inf, 0.01, math.inf, [], "incomplete",
    ))
    heuristic = problem.get_solution(exact=False)
    exact = problem.get_solution(pc_transform=True)
    assert exact.objective == pytest.approx(heuristic.objective)
    assert exact.total_prize == heuristic.total_prize
    assert set(exact.selected_nodes) == set(heuristic.selected_nodes)
    assert {frozenset(e) for e in exact.edges} == {frozenset(e) for e in heuristic.edges}
    assert exact.gap == pytest.approx(heuristic.gap)
