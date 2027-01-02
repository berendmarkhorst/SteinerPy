"""Early feasible solves keep the exact models' constraints and status checks."""

import math

import networkx as nx
import pytest

from steinerpy import Problem, SteinerProblem, PrizeCollectingProblem
from steinerpy import mathematical_model as mm, objects
from steinerpy._selection_model import SelectionModel


def problem_for(kind):
    graph = nx.cycle_graph(6)
    graph.add_edge(1, 4)
    nx.set_edge_attributes(graph, 1, "weight")
    if kind == "degree":
        return SteinerProblem(graph, [[0, 3]], max_degree=2, preprocess=False)
    if kind == "budget":
        return SteinerProblem(graph, [[0, 2, 4]], budget=3, preprocess=False)
    if kind == "hop":
        return objects.HopConstrainedSteinerProblem(graph.to_directed(), 0, [3], hop_limit=3)
    if kind == "node_weighted":
        return objects.NodeWeightedSteinerProblem(graph, [[0, 3]], dict.fromkeys(graph, 1))
    if kind == "penalty":
        return PrizeCollectingProblem(graph, [[0, 3]], dict.fromkeys(graph, 1), penalty_cost=2)
    if kind == "mwcs_budget":
        return objects.BudgetedMaxWeightConnectedSubgraph(
            graph, dict.fromkeys(graph, 1), dict.fromkeys(graph, 1), 3, root=0)
    if kind == "group":
        return objects.GroupSteinerProblem(graph, [[0, 1], [3, 4]])
    if kind == "directed_group":
        return objects.DirectedGroupSteinerProblem(
            graph.to_directed(), [[2, 3], [4, 5]], root=0, hop_limit=4)
    if kind == "partial":
        return objects.PartialTerminalSteinerProblem(
            graph, [[0, 2, 4]], partial_terminals=[0], preprocess=False)
    if kind == "full":
        graph = nx.star_graph(4)
        nx.set_edge_attributes(graph, 1, "weight")
        return objects.FullTerminalSteinerProblem(graph, [[1, 2, 3]], preprocess=False)
    if kind == "composed_group":
        return Problem(graph, groups=[[0, 1], [3, 4]], node_costs={1: 2})
    if kind == "composed_budget":
        return Problem(graph, groups=[[0, 1], [3, 4]], node_costs={1: 2}, budget=3)
    if kind == "composed_forest":
        return Problem(graph, terminals=[[0, 2], [3, 5]], node_costs={1: 2}, max_degree=2)
    if kind == "reward":
        return Problem(
            graph, terminals=[0], node_weights=dict.fromkeys(graph, 1),
            node_costs=dict.fromkeys(graph, 1), node_budget=3, budget=3,
            max_degree=2, hop_limit=3)
    if kind == "reward_directed":
        return Problem(
            graph.to_directed(), root=0, node_prizes=dict.fromkeys(graph, 2),
            node_costs=dict.fromkeys(graph, 1), node_budget=3, budget=3)
    if kind == "coverage":
        return Problem(graph, terminals=[[0, 2], [3, 5]], node_costs={1: 2}, budget=3)
    raise AssertionError(kind)


KINDS = [
    "degree", "budget", "hop", "node_weighted", "penalty", "mwcs_budget",
    "group", "directed_group", "partial", "full", "composed_group",
    "composed_budget", "composed_forest", "reward", "reward_directed", "coverage",
]


@pytest.mark.parametrize("solver", ["highs", "gurobi"])
@pytest.mark.parametrize("kind", KINDS)
def test_feasible_variants_honor_limits_and_do_not_change_exact_defaults(monkeypatch, kind, solver):
    if solver == "gurobi":
        pytest.importorskip("gurobipy")
    configured = []
    original = mm._stop_after_first_incumbent

    def configure(model, backend):
        original(model, backend)
        configured.append(backend)
        if backend == "highs":
            assert model.getOptionValue("mip_max_improving_sols")[1] == 1
        else:
            assert model.Params.SolutionLimit == 1

    monkeypatch.setattr(mm, "_stop_after_first_incumbent", configure)
    monkeypatch.setattr(objects, "_stop_after_first_incumbent", configure)
    problem = problem_for(kind)
    fast = problem.get_solution(exact=False, solver=solver, time_limit=10)
    assert set(configured) == {solver}
    assert math.isfinite(fast.objective)
    assert fast.gap >= 0
    selected = nx.DiGraph() if kind in {"hop", "directed_group", "reward_directed"} else nx.Graph()
    selected.add_edges_from(fast.edges)
    if hasattr(fast, "selected_nodes"):
        selected.add_nodes_from(fast.selected_nodes)
    if kind in {"degree", "composed_forest", "reward"}:
        assert max(dict(selected.degree()).values(), default=0) <= 2
    if kind in {"hop", "reward"}:
        assert len(fast.edges) <= 3
    if kind in {"budget", "composed_budget", "reward", "reward_directed", "coverage"}:
        assert len(fast.edges) <= 3
    if kind in {"mwcs_budget", "reward", "reward_directed"}:
        assert len(fast.selected_nodes) <= 3
    if kind == "partial":
        assert selected.degree(0) == 1
    if kind == "full":
        assert all(selected.degree(v) == 1 for v in (1, 2, 3))
    configured.clear()
    exact = problem.get_solution(solver=solver, time_limit=10)
    assert not configured  # no option leaks into a later exact solve
    if fast.gap == 0:
        assert fast.objective == pytest.approx(exact.objective)


def test_composed_cost_only_keeps_existing_graph_heuristic(monkeypatch):
    graph = nx.path_graph(4)
    problem = Problem(graph, terminals=[0, 3], node_costs={0: 2}, preprocess=False)
    monkeypatch.setattr(mm, "make_model", lambda *a, **k: pytest.fail("MIP should not run"))
    solution = problem.get_solution(exact=False)
    assert solution.objective == 5
    assert solution.gap == 0


def test_coverage_fast_mode_skips_cost_polishing(monkeypatch):
    calls = []
    solve = SelectionModel.solve

    def spy(self, *args):
        calls.append(1)
        return solve(self, *args)

    monkeypatch.setattr(SelectionModel, "solve", spy)
    result = problem_for("coverage").get_solution(exact=False)
    assert len(calls) == 1
    assert math.isinf(result.gap)  # secondary cost optimality was not established


def test_fast_mode_rejects_missing_incumbent(monkeypatch):
    monkeypatch.setattr(SelectionModel, "solve", lambda *a: ("incomplete", False))
    with pytest.raises(RuntimeError, match="without a feasible incumbent"):
        problem_for("reward").get_solution(exact=False)


def test_first_incumbent_limit_does_not_invent_proof(monkeypatch):
    solve = SelectionModel.solve

    def interrupted(self, *args):
        _, available = solve(self, *args)
        return "incomplete", available

    monkeypatch.setattr(SelectionModel, "solve", interrupted)
    solution = problem_for("reward").get_solution(exact=False)
    assert math.isinf(solution.gap)


def test_classic_prizes_with_hops_use_the_constrained_model():
    graph = nx.path_graph(3)
    nx.set_edge_attributes(graph, 1, "weight")
    problem = PrizeCollectingProblem(
        graph, [[0]], dict.fromkeys(graph, 5), penalty_cost=0, hop_limit=0)
    assert not problem._pc_eligible()
    solution = problem.get_solution(exact=False)
    assert solution.edges == []


def test_first_feasible_repeats_connectivity_separation(monkeypatch):
    monkeypatch.setenv("STEINERPY_LP_CUT_ROUNDS", "0")
    graph = nx.Graph()
    graph.add_weighted_edges_from([
        ("r", "s", 1), ("s", "t", 100),
        ("t", "u", 1), ("u", "v", 1), ("v", "t", 1),
    ])
    problem = SteinerProblem(
        graph, [["r", "s", "t", "u"]], max_degree=2, preprocess=False)
    separated = []
    original = mm.find_violated_cuts

    def record(*args, **kwargs):
        cuts = original(*args, **kwargs)
        separated.append(len(cuts))
        return cuts

    monkeypatch.setattr(mm, "find_violated_cuts", record)
    solution = problem.get_solution(exact=False, time_limit=10)
    selected = nx.Graph(solution.edges)
    assert {"r", "s", "t", "u"} <= set(selected)
    assert nx.is_connected(selected)
    assert selected.has_edge("s", "t")
    assert max(dict(selected.degree()).values()) <= 2
    assert solution.objective == sum(graph.edges[e]["weight"] for e in solution.edges)
    assert solution.objective >= 102
    assert any(separated) and separated[-1] == 0
    assert problem.cut_stats["solve_rounds"] > 1
