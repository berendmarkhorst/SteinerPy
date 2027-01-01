"""Reduction scheduling must preserve the later solver's choices."""
import importlib
import math

import networkx as nx
import pytest

from steinerpy import Problem, SteinerProblem
from steinerpy._fastgraph import HAS_SCIPY

pytestmark = pytest.mark.skipif(not HAS_SCIPY, reason="requires scipy")


@pytest.mark.parametrize("n,k,ceiling,eligible", [
    (48_827, 11, 11, True),
    (48_828, 11, 11, False),
    (10, 0, 11, False),
    (10, 1, 11, False),
    (10, 11, 10, False),
    (10, 11, 11, True),
    (10, 2, 0, False),
])
def test_shared_dp_size_guard(monkeypatch, n, k, ceiling, eligible):
    from steinerpy.dreyfus_wagner import dw_size_eligible

    monkeypatch.setenv("STEINERPY_DW_MAX_TERMINALS", str(ceiling))
    assert dw_size_eligible(n, k) is eligible


def _instance():
    graph = nx.complete_bipartite_graph(4, 4)
    nx.set_edge_attributes(graph, 1, "cost")
    graph.add_edge(100, 0, cost=2)
    return graph, [100, 1, 2]


def _check_solution(graph, terminals, solution):
    tree = nx.Graph()
    tree.add_nodes_from(terminals)
    tree.add_edges_from(solution.original_selected_edges)
    assert nx.is_tree(tree)
    assert solution.objective == pytest.approx(
        sum(graph[u][v]["cost"] for u, v in solution.original_selected_edges)
    )


def _record_long_edge(monkeypatch):
    import steinerpy.graph_reducer as reducer
    original = reducer.long_edge_deletions
    calls = []

    def record(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(reducer, "long_edge_deletions", record)
    return calls


def test_dp_aware_stops_heavy_tests_and_recovers_fixed_edges(monkeypatch):
    import steinerpy.graph_reducer as reducer

    def unexpected(*args, **kwargs):
        pytest.fail("eligible core should skip expensive reduction tests")

    for name in ("_voronoi2", "special_distance_deletions", "long_edge_deletions",
                 "bound_based_deletions", "_pseudo_eliminate_pass"):
        monkeypatch.setattr(reducer, name, unexpected)
    graph, terminals = _instance()
    original_edges = list(graph.edges(data=True))
    problem = Problem(graph, terminals=terminals, weight="cost", dp_aware=True)
    assert problem.implementation._dw_eligible()
    assert problem.implementation.reduction_tracker.fixed_cost == 2
    solution = problem.get_solution()
    assert solution.gap == 0
    assert solution.objective == pytest.approx(5)
    _check_solution(graph, terminals, solution)
    assert list(graph.edges(data=True)) == original_edges


def test_terminal_contraction_can_enter_dp_range(monkeypatch):
    import steinerpy.graph_reducer as reducer

    def unexpected(*args, **kwargs):
        pytest.fail("post-contraction terminal count should permit early stop")

    monkeypatch.delenv("STEINERPY_DW_MAX_TERMINALS", raising=False)
    monkeypatch.setattr(reducer, "long_edge_deletions", unexpected)
    graph = nx.complete_bipartite_graph(12, 12)
    nx.set_edge_attributes(graph, 1, "weight")
    graph.add_edge(100, 0, weight=2)
    terminals = [100] + list(range(11))
    problem = SteinerProblem(graph, [terminals], dp_aware=True)
    assert len(set(terminals)) == 12
    assert len(problem.terminal_groups[0]) == 11
    assert problem._dw_eligible()
    solution = problem.get_solution()
    assert solution.gap == 0
    assert solution.objective == pytest.approx(13)
    tree = graph.edge_subgraph(solution.original_selected_edges)
    assert set(terminals) <= set(tree)
    assert nx.is_tree(tree)
    assert sum(data["weight"] for _, _, data in tree.edges(data=True)) == 13


def test_default_keeps_requested_reductions(monkeypatch):
    calls = _record_long_edge(monkeypatch)
    graph, terminals = _instance()
    SteinerProblem(graph, [terminals], weight="cost")
    assert calls


def test_voronoi_contraction_can_enter_dp_range_before_mst(monkeypatch):
    import steinerpy.graph_reducer as reducer

    def unexpected(*args, **kwargs):
        pytest.fail("the terminal MST is only needed after contraction tests")

    monkeypatch.setenv("STEINERPY_DW_MAX_TERMINALS", "2")
    monkeypatch.setattr(reducer, "_terminal_mst", unexpected)
    graph = nx.complete_bipartite_graph(4, 4)
    nx.set_edge_attributes(graph, 1, "cost")
    for v in (5, 6, 7):
        graph[0][v]["cost"] = 3
    terminals = [0, 1, 2]
    problem = Problem(graph, terminals=terminals, weight="cost", dp_aware=True)
    assert len(problem.implementation.terminal_groups[0]) == 2
    solution = problem.get_solution(threads=1)
    assert solution.objective == 3 and solution.gap == 0
    _check_solution(graph, terminals, solution)


def test_large_classic_tree_stops_before_pool_unless_overridden(monkeypatch):
    import steinerpy.graph_reducer as reducer

    graph, terminals = _instance()
    monkeypatch.setattr(reducer, "_LONG_EDGE_PARALLEL_MIN_NODES", graph.number_of_edges())
    monkeypatch.setenv("STEINERPY_REDUCE_JOBS", "1")
    monkeypatch.setenv("STEINERPY_DW_MAX_TERMINALS", "11")
    calls = _record_long_edge(monkeypatch)
    problem = Problem(graph, terminals=terminals, weight="cost")
    assert not calls
    solution = problem.get_solution(threads=1)
    assert solution.objective == 5 and solution.gap == 0
    _check_solution(graph, terminals, solution)
    for options in ({"dp_aware": False}, {"long_edge": True}, {"heavy": True}):
        calls.clear()
        Problem(graph, terminals=terminals, weight="cost", **options)
        assert calls


@pytest.mark.parametrize("guard", ["terminal_cap", "disabled", "scipy"])
def test_dp_unavailable_keeps_reductions(monkeypatch, guard):
    if guard == "scipy":
        import steinerpy._fastgraph as fastgraph
        monkeypatch.setattr(fastgraph, "HAS_SCIPY", False)
    else:
        monkeypatch.setenv("STEINERPY_DW_MAX_TERMINALS",
                           "2" if guard == "terminal_cap" else "0")
    calls = _record_long_edge(monkeypatch)
    graph, terminals = _instance()
    problem = SteinerProblem(graph, [terminals], weight="cost", dp_aware=True,
                             contract_terminals=False)
    assert calls
    assert not problem._dw_eligible()


@pytest.mark.parametrize("scope", ["forest", "budget", "max_degree", "hop_limit",
                                    "enumeration", "no_preprocess"])
def test_unsupported_scope_never_schedules_for_dp(monkeypatch, scope):
    module = importlib.import_module("steinerpy.dreyfus_wagner")

    def unexpected(*args):
        pytest.fail("DP scheduling must not run for this problem")

    monkeypatch.setattr(module, "dw_size_eligible", unexpected)
    graph, terminals = _instance()
    groups = [terminals]
    options = {"dp_aware": True}
    if scope == "forest":
        groups = [terminals[:2], [2, 3]]
    elif scope == "enumeration":
        options["enumeration_safe"] = True
    elif scope == "no_preprocess":
        options["preprocess"] = False
    else:
        options[scope] = 4
    SteinerProblem(graph, groups, weight="cost", **options)


def test_disabling_dp_after_construction_keeps_exact_fallback(monkeypatch):
    graph, terminals = _instance()
    problem = SteinerProblem(graph, [terminals], weight="cost", dp_aware=True)
    assert problem._dw_eligible()
    monkeypatch.setenv("STEINERPY_DW_MAX_TERMINALS", "0")
    assert not problem._dw_eligible()
    solution = problem.get_solution(time_limit=10)
    assert solution.gap == 0
    assert solution.objective == pytest.approx(5)
    _check_solution(graph, terminals, solution)


def test_heuristic_mode_remains_available():
    graph, terminals = _instance()
    problem = SteinerProblem(graph, [terminals], weight="cost", dp_aware=True)
    solution = problem.get_solution(exact=False)
    _check_solution(graph, terminals, solution)
    assert solution.objective >= 5


def test_gurobi_availability_still_checked(monkeypatch):
    import steinerpy.mathematical_model as model

    def unavailable():
        raise ImportError("test unavailable backend")

    monkeypatch.setattr(model, "_check_gurobipy", unavailable)
    graph, terminals = _instance()
    problem = SteinerProblem(graph, [terminals], weight="cost", dp_aware=True)
    with pytest.raises(ImportError, match="test unavailable backend"):
        problem.get_solution(solver="gurobi")


def test_disconnected_dp_result_keeps_ilp_fallback():
    graph = nx.disjoint_union(nx.complete_graph(4), nx.complete_graph(4))
    problem = SteinerProblem(graph, [[0, 4]], contract_terminals=False,
                             dp_aware=True)
    assert problem._dw_eligible()
    solution = problem.get_solution(time_limit=10)
    assert math.isinf(solution.objective)
    assert math.isinf(solution.gap)
    assert solution.original_selected_edges == []


@pytest.mark.parametrize("groups", [[], [[0]], [[0, 0]]])
def test_trivial_terminal_sets_keep_zero_solution(groups):
    graph = nx.complete_graph(4)
    solution = SteinerProblem(graph, groups, dp_aware=True).get_solution()
    assert solution.objective == 0
    assert solution.gap == 0
    assert solution.original_selected_edges == []
