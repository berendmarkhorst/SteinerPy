"""Temporary integration checks for the three independently developed changes."""
import networkx as nx
import pytest
from steinerpy import Problem, SteinerProblem
import steinerpy.graph_reducer as reducer


def instance():
    graph = nx.complete_bipartite_graph(4, 4)
    nx.set_edge_attributes(graph, 1, 'weight')
    graph.add_edge(100, 0, weight=0)
    return graph, [100, 1, 2]


def check(graph, terminals, result, optimum):
    tree = nx.Graph(result.original_selected_edges)
    assert nx.is_tree(tree)
    assert set(terminals) <= set(tree)
    assert result.objective == optimum
    assert result.gap == 0
    assert sum(graph[u][v]['weight'] for u, v in tree.edges()) == optimum
    assert len(result.original_selected_edges) == tree.number_of_edges()


def test_zero_recovery_with_dp_early_stop(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail('DP-compatible zero quotient should skip expensive tests')
    for name in ('bound_based_deletions', 'long_edge_deletions',
                 'special_distance_deletions', '_pseudo_eliminate_pass'):
        monkeypatch.setattr(reducer, name, unexpected)
    graph, terminals = instance()
    problem = Problem(graph, terminals=terminals, dp_aware=True,
                      contract_zero_cost=True)
    assert problem.implementation.reduction_tracker.zero_components
    assert problem.implementation._dw_eligible()
    check(graph, terminals, problem.get_solution(threads=1), 3)


@pytest.mark.parametrize('fallback', [False, True])
def test_zero_recovery_bnd_and_disabled_dp(monkeypatch, fallback):
    monkeypatch.setenv('STEINERPY_DW_MAX_TERMINALS', '0')
    calls = []
    original = reducer._sph_upper_bound
    def sph(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)
    monkeypatch.setattr(reducer, '_sph_upper_bound', sph)
    if fallback:
        monkeypatch.setattr(reducer, '_terminal_mst_upper_bound',
                            lambda *args: float('inf'))
    graph, terminals = instance()
    problem = SteinerProblem(graph, [terminals], dp_aware=True,
                             contract_zero_cost=True, contract_terminals=False,
                             special_distance=False, long_edge=False,
                             replace_nodes=False, bound_based=True)
    assert problem.reduction_tracker.zero_components
    assert not problem._dw_eligible()
    assert bool(calls) is fallback
    check(graph, terminals, problem.get_solution(threads=1, time_limit=10), 3)


def test_zero_quotient_trivial_solution_with_dp_policy():
    graph = nx.Graph()
    graph.add_weighted_edges_from([(0, 1, 0), (1, 2, 0), (1, 3, 0), (8, 9, 0)])
    problem = SteinerProblem(graph, [[0, 2]], dp_aware=True,
                             contract_zero_cost=True)
    assert len(problem.terminal_groups[0]) == 1
    check(graph, [0, 2], problem.get_solution(threads=1), 0)
