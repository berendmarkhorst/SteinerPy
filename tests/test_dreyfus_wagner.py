"""Tests for the Dreyfus–Wagner few-terminal dynamic program."""
import math
import importlib
import random

import networkx as nx
import pytest

from steinerpy import GroupSteinerProblem, RectilinearSteinerProblem, SteinerProblem
from steinerpy._fastgraph import HAS_SCIPY
from steinerpy.dreyfus_wagner import dw_max_terminals

if HAS_SCIPY:
    from steinerpy.dreyfus_wagner import dreyfus_wagner

pytestmark = pytest.mark.skipif(not HAS_SCIPY, reason="requires scipy")


def _random_instance(n, m, k, seed, wmax=10, wmin=1):
    rng = random.Random(seed)
    while True:
        G = nx.gnm_random_graph(n, m, seed=seed)
        if nx.is_connected(G):
            break
        seed += 10007
    for u, v in G.edges():
        G[u][v]["weight"] = rng.randint(wmin, wmax)
    return G, rng.sample(sorted(G.nodes()), k)


def _edge_cost(G, edges, weight="weight"):
    return sum(G[u][v].get(weight, 1) for u, v in edges)


def _spans(edges, terminals):
    H = nx.Graph(edges)
    H.add_nodes_from(terminals)
    return any(set(terminals) <= c for c in nx.connected_components(H))


@pytest.mark.parametrize("native,default", [(None, 11), (object(), 16)])
def test_dw_max_terminals_env(monkeypatch, native, default):
    monkeypatch.setattr("steinerpy.dreyfus_wagner._native_forward", native)
    monkeypatch.setenv("STEINERPY_DW_MAX_TERMINALS", "0")
    assert dw_max_terminals() == 0
    monkeypatch.setenv("STEINERPY_DW_MAX_TERMINALS", "13")
    assert dw_max_terminals() == 13
    monkeypatch.delenv("STEINERPY_DW_MAX_TERMINALS")
    assert dw_max_terminals() == default
    monkeypatch.setenv("STEINERPY_DW_MAX_TERMINALS", "invalid")
    assert dw_max_terminals() == default


def test_native_terminal_limit_accounts_for_work_memory_and_overrides(monkeypatch):
    import steinerpy.dreyfus_wagner as dw

    monkeypatch.delenv("STEINERPY_DW_MAX_TERMINALS", raising=False)
    monkeypatch.setattr(dw, "_native_forward", object())
    assert dw.dw_size_eligible(300, 16)
    assert not dw.dw_size_eligible(300, 17)
    assert not dw.dw_size_eligible(500, 16)
    assert dw.dw_size_eligible(24000, 12)
    assert not dw.dw_size_eligible(25000, 12)
    monkeypatch.setenv("STEINERPY_DW_MAX_TERMINALS", "16")
    assert dw.dw_size_eligible(500, 16)
    assert not dw.dw_size_eligible(1600, 16)


def test_default_eleven_terminal_dp_and_override(monkeypatch):
    monkeypatch.delenv("STEINERPY_DW_MAX_TERMINALS", raising=False)
    graph = nx.star_graph(11)
    nx.set_edge_attributes(graph, 1, "weight")
    # Costlier terminal-to-terminal edges keep this from being a trivial tree.
    graph.add_edges_from((i, i % 11 + 1, {"weight": 3}) for i in range(1, 12))
    problem = SteinerProblem(graph, [list(range(1, 12))], preprocess=False)
    assert problem._dw_eligible()
    import steinerpy.dreyfus_wagner as dw_module
    original = dw_module.dreyfus_wagner
    calls = []

    def record(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(dw_module, "dreyfus_wagner", record)
    solution = problem.get_solution(decompose=False)
    assert calls == [True]
    assert solution.objective == pytest.approx(11)
    assert solution.gap == 0
    assert _spans(solution.original_selected_edges, range(1, 12))
    assert _edge_cost(graph, solution.original_selected_edges) == pytest.approx(11)

    monkeypatch.setenv("STEINERPY_DW_MAX_TERMINALS", "10")
    assert not problem._dw_eligible()
    monkeypatch.setenv("STEINERPY_DW_MAX_TERMINALS", "0")
    assert not problem._dw_eligible()


def test_default_terminal_boundary_and_memory_guard(monkeypatch):
    monkeypatch.delenv("STEINERPY_DW_MAX_TERMINALS", raising=False)
    monkeypatch.setattr("steinerpy.dreyfus_wagner._native_forward", None)
    graph = nx.complete_graph(12)
    problem = SteinerProblem(graph, [list(range(12))], preprocess=False)
    assert not problem._dw_eligible()
    problem.terminal_groups = [list(range(11))]
    assert problem._dw_eligible()
    # Check the existing label cap without constructing a large graph.
    monkeypatch.setattr(problem.graph, "number_of_nodes", lambda: 48_827)
    assert problem._dw_eligible()
    monkeypatch.setattr(problem.graph, "number_of_nodes", lambda: 48_828)
    assert not problem._dw_eligible()


def test_trivial_cases():
    G = nx.path_graph(4)
    for u, v in G.edges():
        G[u][v]["weight"] = 2
    assert dreyfus_wagner(G, []) == (0.0, [])
    assert dreyfus_wagner(G, [2]) == (0.0, [])
    # two terminals: shortest path
    cost, edges = dreyfus_wagner(G, [0, 3])
    assert cost == 6
    assert sorted(tuple(sorted(e)) for e in edges) == [(0, 1), (1, 2), (2, 3)]


def test_star_with_steiner_point():
    # Optimal tree must use the non-terminal hub.
    G = nx.star_graph(4)  # hub 0, leaves 1..4
    for u, v in G.edges():
        G[u][v]["weight"] = 1
    G.add_edge(1, 2, weight=5)
    cost, edges = dreyfus_wagner(G, [1, 2, 3])
    assert cost == 3
    assert _spans(edges, [1, 2, 3])


def test_zero_weight_edges():
    # Zero-cost connector edges (as used by the group-Steiner transform).
    G = nx.path_graph(3)
    G[0][1]["weight"] = 0
    G[1][2]["weight"] = 0
    cost, edges = dreyfus_wagner(G, [0, 2])
    assert cost == 0.0
    assert _spans(edges, [0, 2])


def test_tied_shortest_paths_reconstruct_a_valid_optimum():
    # Two equal routes between each side of the terminal set exercise both
    # Dijkstra predecessor ties and tied merge choices during reconstruction.
    G = nx.cycle_graph(6)
    for u, v in G.edges():
        G[u][v]["weight"] = 1

    cost, edges = dreyfus_wagner(G, [0, 2, 4])

    assert cost == pytest.approx(4.0)
    assert _edge_cost(G, edges) == pytest.approx(cost)
    assert _spans(edges, [0, 2, 4])


def test_disconnected_terminals():
    G = nx.Graph()
    G.add_edge(0, 1, weight=1)
    G.add_edge(2, 3, weight=1)
    cost, edges = dreyfus_wagner(G, [0, 3])
    assert math.isinf(cost) and edges == []


def test_dijkstra_searches_share_one_csr(monkeypatch):
    """Terminal and virtual-source searches share a single graph."""
    module = importlib.import_module("steinerpy.dreyfus_wagner")
    real_csr_matrix = module.csr_matrix
    calls = []

    def counting_csr_matrix(*args, **kwargs):
        calls.append(None)
        return real_csr_matrix(*args, **kwargs)

    monkeypatch.setattr(module, "csr_matrix", counting_csr_matrix)
    graph, terminals = _random_instance(30, 90, 6, seed=404)
    cost, edges = module.dreyfus_wagner(graph, terminals)

    assert math.isfinite(cost)
    assert _spans(edges, terminals)
    assert len(calls) == 1


def test_forward_dp_does_not_retain_predecessor_families(monkeypatch):
    """Predecessors are requested only for states visited in reconstruction."""
    module = importlib.import_module("steinerpy.dreyfus_wagner")
    real_dijkstra = module._sp_dijkstra
    predecessor_calls = 0

    def counting_dijkstra(*args, **kwargs):
        nonlocal predecessor_calls
        if kwargs.get("return_predecessors", False):
            predecessor_calls += 1
        return real_dijkstra(*args, **kwargs)

    monkeypatch.setattr(module, "_sp_dijkstra", counting_dijkstra)
    graph, terminals = _random_instance(40, 120, 6, seed=405)

    cost, edges = module.dreyfus_wagner(graph, terminals)

    assert math.isfinite(cost)
    assert _spans(edges, terminals)
    # The old implementation requested predecessors for all 2^(k-1)-1 states
    # (31 here). Label-only reconstruction visits at most a binary tree of
    # 2*(k-1)-1 states.
    assert predecessor_calls <= 2 * (len(terminals) - 1) - 1


def test_disconnected_grow_step_with_infinite_virtual_weights():
    """The reusable virtual row may contain inf for unreachable vertices."""
    graph = nx.Graph()
    graph.add_weighted_edges_from([(0, 1, 1), (1, 2, 1), (3, 4, 1)])

    cost, edges = dreyfus_wagner(graph, [0, 2, 4])

    assert math.isinf(cost)
    assert edges == []


@pytest.mark.parametrize("seed", range(8))
def test_matches_ilp_on_random_instances(monkeypatch, seed):
    n = 25 + 5 * seed
    G, terminals = _random_instance(n, 3 * n, 3 + seed % 5, seed=seed)

    cost, edges = dreyfus_wagner(G, terminals)
    assert _spans(edges, terminals)
    assert cost == pytest.approx(_edge_cost(G, edges))

    # ILP reference with the DP auto-selection disabled.
    monkeypatch.setenv("STEINERPY_DW_MAX_TERMINALS", "0")
    ref = SteinerProblem(G, [terminals]).get_solution(time_limit=120)
    assert ref.gap == pytest.approx(0.0, abs=1e-6)
    assert cost == pytest.approx(ref.objective)


def test_auto_selected_in_get_solution_with_preprocessing():
    G, terminals = _random_instance(60, 150, 6, seed=101)
    # With the full default reduction stack this instance is solved outright in
    # preprocessing; use the structural reductions only so the DP is the one
    # doing the solving (still exercising the degree-2 back-mapping).
    prob = SteinerProblem(G, [terminals], heavy=False, contract_terminals=False,
                          bound_based=False)
    assert prob._dw_eligible()
    sol = prob.get_solution(time_limit=120)
    assert sol.gap == 0.0
    # The mapped-back solution must span the terminals in the ORIGINAL graph
    # at the reported cost.
    assert _spans(sol.edges, terminals)
    assert sol.objective == pytest.approx(_edge_cost(G, sol.edges))

    # And the full default stack (which may pre-solve the instance entirely)
    # must agree on the objective.
    full = SteinerProblem(G, [terminals]).get_solution(time_limit=120)
    assert full.objective == pytest.approx(sol.objective)
    assert _spans(full.edges, terminals)


def test_not_selected_above_terminal_cap(monkeypatch):
    G, terminals = _random_instance(30, 80, 6, seed=7)
    monkeypatch.setenv("STEINERPY_DW_MAX_TERMINALS", "5")
    assert not SteinerProblem(G, [terminals], preprocess=False)._dw_eligible()
    monkeypatch.setenv("STEINERPY_DW_MAX_TERMINALS", "6")
    assert SteinerProblem(G, [terminals], preprocess=False)._dw_eligible()


def test_not_eligible_for_forest_or_modifiers():
    G, terminals = _random_instance(30, 80, 6, seed=8)
    half = len(terminals) // 2
    assert not SteinerProblem(
        G, [terminals[:half], terminals[half:]], preprocess=False
    )._dw_eligible()
    assert not SteinerProblem(
        G, [terminals], preprocess=False, max_degree=3
    )._dw_eligible()
    assert not SteinerProblem(
        G, [terminals], preprocess=False, budget=10
    )._dw_eligible()


def test_group_steiner_via_dw():
    # Group-Steiner transform introduces zero-cost super-terminal connectors;
    # the DP must return the same objective as the ILP.
    G, nodes = _random_instance(30, 80, 6, seed=9)
    groups = [nodes[:3], nodes[3:]]
    sol = GroupSteinerProblem(G, groups).get_solution(time_limit=120)
    import os
    os.environ["STEINERPY_DW_MAX_TERMINALS"] = "0"
    try:
        ref = GroupSteinerProblem(G, groups).get_solution(time_limit=120)
    finally:
        del os.environ["STEINERPY_DW_MAX_TERMINALS"]
    assert sol.objective == pytest.approx(ref.objective)


def test_rectilinear_via_dw():
    points = [(0, 0), (4, 0), (0, 4), (3, 3)]
    sol = RectilinearSteinerProblem(points).get_solution(time_limit=120)
    import os
    os.environ["STEINERPY_DW_MAX_TERMINALS"] = "0"
    try:
        ref = RectilinearSteinerProblem(points).get_solution(time_limit=120)
    finally:
        del os.environ["STEINERPY_DW_MAX_TERMINALS"]
    assert sol.objective == pytest.approx(ref.objective)
