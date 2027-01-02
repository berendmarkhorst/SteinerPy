"""Composed starts must remain feasible in original graph coordinates."""

import math

import highspy as hp
import networkx as nx
import pytest

from steinerpy import Problem
from steinerpy._feature_composition import FeatureComposition
from steinerpy._selection_model import SelectionModel
from . import test_budget_forest

solver = test_budget_forest.solver


@pytest.mark.parametrize("preprocess", [False, True])
def test_group_start_uses_original_arcs_and_current_costs(preprocess, solver):
    graph = nx.DiGraph()
    graph.add_weighted_edges_from([(0, 1, 1), (1, 0, 9), (1, 2, 1), (0, 2, 1)])
    options = dict(root=0, groups=[[2]], node_costs={1: 1, 2: 3}, preprocess=preprocess)
    previous = Problem(graph, **options).get_solution(solver=solver)
    assert previous.edges == [(0, 2)] and previous.objective == 4
    graph[0][2]["weight"] = 5
    problem = Problem(graph, **options)
    fallback = problem.get_solution(time_limit=0, solver=solver, warm_start=previous)
    assert fallback.edges == [(0, 2)] and fallback.objective == 8
    assert fallback.selected_nodes == [0, 2] and math.isinf(fallback.gap)
    result = problem.get_solution(solver=solver, warm_start=previous)
    assert result.objective == 6 and result.gap == 0
    assert result.edges == [(0, 1), (1, 2)]
    with pytest.raises(TypeError, match="exact=True"):
        problem.get_solution(warm_start=previous, exact=False)
    with pytest.raises(ValueError, match="warm_start"):
        problem.get_solution(warm_start=[(1, 0), (1, 2)])


@pytest.mark.parametrize(
    "constraint",
    [
        dict(mandatory_edges=[(0, 2)]),
        dict(dependencies=[(("node", 1), ("edge", (0, 2)))]),
        dict(node_budget=1),
        dict(max_degree=1),
        dict(hop_limit=1),
        dict(degree_limits={1: 1}),
        dict(partial_terminals=[1]),
        dict(edge_limits={"weight": 1}),
    ],
)
def test_start_checked_before_solving(constraint):
    graph = nx.cycle_graph(3)
    nx.set_edge_attributes(graph, 1, "weight")
    problem = Problem(
        graph, terminals=[0, 1, 2], node_costs={1: 2}, preprocess=True, **constraint
    )
    with pytest.raises(ValueError, match="warm_start"):
        problem.get_solution(warm_start=[(0, 1), (1, 2)], time_limit=0)


def test_nonempty_signed_selection_and_isolated_start(solver):
    problem = Problem(nx.empty_graph(2), node_weights={0: -3, 1: -2})
    strategy = FeatureComposition(problem._spec, require_nonempty=True)
    with pytest.raises(ValueError, match="at least one node"):
        strategy.get_solution(warm_start=[])
    result = strategy.get_solution(solver=solver, warm_start=nx.empty_graph(1))
    assert result.selected_nodes == [1] and result.objective == -2 and result.gap == 0


@pytest.mark.parametrize("outcome", ["incomplete", "invalid", "optimal", "infeasible"])
def test_missing_incumbent_or_contradictory_proof(monkeypatch, outcome):
    problem = Problem(nx.cycle_graph(3), terminals=[0, 2], node_costs={1: 2})

    def interrupt(self, objective, deadline):
        if outcome == "invalid":
            self.selection = lambda: ([], [0])
            return "incomplete", True
        self.selection = lambda: ([(0, 1), (1, 2)], [0, 1, 2])
        self.objective_value = lambda: 4
        return outcome, outcome == "optimal"

    monkeypatch.setattr(SelectionModel, "solve", interrupt)
    if outcome in {"incomplete", "invalid"}:
        answer = problem.get_solution(warm_start=[(2, 0)])
        assert answer.objective == 1 and math.isinf(answer.gap)
    else:
        with pytest.raises(RuntimeError, match="disagrees|infeasibility"):
            problem.get_solution(warm_start=[(2, 0)])


@pytest.mark.parametrize("phase", ["primary", "secondary", "invalid_secondary"])
@pytest.mark.parametrize("better_start", [True, False])
def test_budget_interruption_keeps_best_feasible_network(
    monkeypatch, phase, better_start
):
    graph = nx.cycle_graph(3)
    graph[0][2]["weight"] = 3
    problem = Problem(graph, terminals=[0, 2], node_costs={}, budget=3)
    cheap, expensive = [(0, 1), (1, 2)], [(0, 2)]
    start, found = (cheap, expensive) if better_start else (expensive, cheap)
    calls = []

    def interrupt(self, objective, deadline):
        calls.append(self.start[0])
        if len(calls) == 2:
            if phase == "invalid_secondary":
                self.selection = lambda: ([], [0])
                return "incomplete", True
            return "incomplete", False
        self.selection = lambda: (found, list(nx.Graph(found)))
        self.value = lambda x: 1
        return ("incomplete" if phase == "primary" else "optimal"), True

    monkeypatch.setattr(SelectionModel, "solve", interrupt)
    solution = problem.get_solution(warm_start=start)
    assert calls == ([start] if phase == "primary" else [start, cheap])
    assert solution.edges == cheap and math.isinf(solution.gap)
    assert solution.total_cost == 2 and solution.connected_terminals == 2


def test_highs_reapplies_start_after_objective_changes_and_strengthening(monkeypatch):
    problem = Problem(nx.path_graph(3), terminals=[0, 2], node_costs={}, budget=2)
    events = []
    for name in ("setObjective", "setSolution", "run"):
        original = getattr(hp.Highs, name)

        def record(self, *args, name=name, original=original, **kwargs):
            events.append(name)
            return original(self, *args, **kwargs)

        monkeypatch.setattr(hp.Highs, name, record)
    optimize = SelectionModel._optimize

    def first_probe_timeout(self, objective, deadline):
        outcome = optimize(self, objective, deadline)
        return ("incomplete", False) if events.count("run") == 1 else outcome

    monkeypatch.setattr(SelectionModel, "_optimize", first_probe_timeout)
    monkeypatch.setattr(SelectionModel, "_time_limit_reached", lambda self: True)
    solution = problem.get_solution(warm_start=[(1, 0)])
    assert events == ["setObjective", "setSolution", "run"] * 3
    assert solution.connected_terminals == 2 and solution.gap == 0
