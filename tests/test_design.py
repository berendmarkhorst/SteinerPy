"""Network design constraints checked against original graph selections."""

from itertools import combinations

import networkx as nx
import pytest

from steinerpy import AlternativeSolutionPool, Problem
from .test_directed_group_steiner import solver


@pytest.mark.parametrize("directed", [True, False])
@pytest.mark.parametrize("preprocess", [True, False])
@pytest.mark.parametrize(
    "options",
    [
        {"edge_limits": {"rail": 0, "weight": 4}, "node_limits": {"pop": 3}},
        {"degree_limits": {1: (2, 2), 0: 1}, "max_degree": 2},
        {"mandatory_edges": [(1, 2)]},
        {"dependencies": [(("node", 1), ("edge", (2, 3)))]},
        {"node_limits": {"pop": (3, 5)}, "edge_limits": {"weight": (2, None)}},
        {
            "mandatory_edges": [(0, 1)],
            "degree_limits": {1: (2, 3)},
            "dependencies": [(("edge", (0, 1)), ("node", 2))],
            "node_limits": {"pop": (5, 5)},
            "edge_limits": {"rail": 1},
        },
    ],
)
def test_design_oracle(directed, preprocess, options, solver):
    g = nx.DiGraph() if directed else nx.Graph()
    g.add_weighted_edges_from([(0, 1, 1), (0, 2, 1), (1, 2, 1), (1, 3, 1), (2, 3, 1)])
    g[1][3]["rail"] = 1
    nx.set_node_attributes(g, {1: 2, 2: 3}, "pop")
    p = Problem(g, terminals=[0, 3], root=0, preprocess=preprocess, **options)
    feasible = {}
    for count in range(1, len(g.edges) + 1):
        for edges in combinations(g.edges, count):
            h = g.edge_subgraph(edges)
            if not {0, 3} <= set(h):
                continue
            if directed and nx.descendants(h, 0) != set(h) - {0}:
                continue
            if not directed and not nx.is_connected(h):
                continue
            if "max_degree" in options and max(dict(h.degree()).values()) > 2:
                continue
            if not all(h.has_edge(*e) for e in options.get("mandatory_edges", [])):
                continue
            if "dependencies" in options:
                if "mandatory_edges" in options:
                    if 2 not in h:
                        continue
                elif 1 in h and not h.has_edge(2, 3):
                    continue
            totals = {
                "rail": int(h.has_edge(1, 3)),
                "weight": count,
                "pop": 2 * (1 in h) + 3 * (2 in h),
                **dict(h.degree()),
            }
            valid = True
            for key in ("degree_limits", "node_limits", "edge_limits"):
                for item, bounds in options.get(key, {}).items():
                    if item not in totals:
                        continue
                    lo, hi = bounds if isinstance(bounds, tuple) else (0, bounds)
                    valid &= totals[item] >= lo and (hi is None or totals[item] <= hi)
            if valid:
                feasible[frozenset(edges)] = count
    best = min(feasible.values())
    assert p.get_solution(solver=solver).objective == best
    pool = p.get_optimal_solutions(limit=50, solver=solver)
    assert pool.exhausted
    assert {frozenset(s.edges) for s in pool} == {
        e for e in feasible if feasible[e] == best
    }


@pytest.mark.parametrize("directed", [False, True])
def test_forced_cycle_and_dependencies(directed):
    g = nx.DiGraph() if directed else nx.Graph()
    t = ("T", 1)
    g.add_edges_from([(0, 1), (1, t), (t, 0)])
    p = Problem(
        g,
        root=0,
        terminals=[0, 1, t],
        mandatory_edges=[(0, 1)],
        dependencies=[
            (("edge", (0, 1)), ("edge", (1, t))),
            (("edge", (1, t)), ("node", t)),
            (("node", t), ("edge", (t, 0))),
            (("node", t), ("node", 1)),
            (("edge", (t, 0)), ("edge", (0, 1))),
        ],
    )
    assert len(p.get_solution().edges) == 3
    assert len(p.get_alternative_solutions().solutions[0].edges) == 3


def test_preprocessed_references_and_orientation():
    g = nx.path_graph(3)
    g[1][2]["weight"] = 10
    opts = dict(terminals=[0, 1], budget=2, preprocess=True)
    for extra in (
        dict(mandatory_edges=[(2, 1)]),
        dict(dependencies=[(("node", 0), ("edge", (2, 1)))]),
    ):
        assert Problem(g, **opts, **extra).get_optimal_solutions().exhausted
        with pytest.raises(RuntimeError):
            Problem(g, **opts, **extra).get_solution()
    p = Problem(
        g,
        **opts,
        mandatory_edges=[(1, 0)],
        dependencies=[(("edge", (2, 1)), ("node", 2))],
    )
    assert p.get_solution().edges == [(0, 1)]
    with pytest.raises(ValueError):
        Problem(nx.DiGraph([(0, 1)]), root=0, terminals=[1], mandatory_edges=[(1, 0)])


@pytest.mark.parametrize("root, cost", [(None, 1), (0, 6)])
def test_quota_only_snapshot(root, cost):
    g = nx.Graph()
    g.add_weighted_edges_from([(0, 1, 5), (1, 2, 1)])
    nx.set_node_attributes(g, {1: 3, 2: 2}, "people")
    limits = {"people": (5, 5)}
    p = Problem(g, root=root, node_limits=limits)
    limits.clear()
    g.clear()
    assert p.get_solution().objective == cost


def test_forest_groups_and_rewards():
    g = nx.path_graph(5)
    nx.set_edge_attributes(g, 1, "work")
    p = Problem(
        g,
        terminals=[[0, 1], [3, 4]],
        groups=[[1, 2]],
        edge_limits={"work": 2},
        node_prizes={2: 9},
    )
    # The group may collect the prize as its own singleton component.
    assert p.get_solution().objective == 2
    p = Problem(
        g,
        terminals=[[0, 1], [3, 4]],
        groups=[[1]],
        edge_limits={"work": 2},
        node_prizes={2: 9},
    )
    assert p.get_solution().objective == 11
    p = Problem(g, groups=[[0]], node_weights={2: 9}, edge_limits={"work": 1})
    assert p.get_solution().objective == 0


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(edge_limits={"missing": 1}),
        dict(node_limits={"p": (2, 1)}),
        dict(node_limits={"p": (None, None)}),
        dict(degree_limits={0: 1.5}),
        dict(degree_limits={5: 1}),
        dict(edge_limits={"r": float("inf")}),
        dict(dependencies=[(("node", 1), ("wrong", 0))]),
        dict(mandatory_edges=[(0, 9)]),
        dict(edge_limits={"r": -1}),
        dict(node_limits={"p": True}),
    ],
)
def test_invalid_design(kwargs):
    g = nx.path_graph(2)
    g[0][1]["r"] = g.nodes[0]["p"] = 1
    with pytest.raises(ValueError):
        Problem(g, terminals=[0, 1], **kwargs)


def test_alternatives_pairwise(solver):
    g = nx.Graph()
    g.add_weighted_edges_from(
        [
            (0, 4, 100),
            (0, 1, 50),
            (1, 4, 51),
            (1, 2, 25),
            (2, 4, 30),
            (0, 3, 50),
            (3, 4, 56),
            (4, 5, 0),
        ]
    )
    p = Problem(g, terminals=[0, 4])
    pool = p.get_alternative_solutions(min_edge_difference=3, solver=solver)
    assert isinstance(pool, AlternativeSolutionPool)
    assert pool.exhausted and pool.optimal_objective == 100
    assert sorted(s.objective for s in pool) == [100, 101, 105]
    assert all(5 not in s.selected_nodes for s in pool)
    assert all(len(set(a.edges) ^ set(b.edges)) >= 3 for a, b in combinations(pool, 2))
    for s in pool:
        assert s.relative_deviation == pytest.approx((s.objective - 100) / 100)
        assert (s.gap == 0) == (s.objective == 100)
    assert len(p.get_alternative_solutions(min_edge_difference=4, solver=solver)) == 2


def test_alternative_zero_cost_and_limits():
    g = nx.cycle_graph(4)
    nx.set_edge_attributes(g, 0, "weight")
    p = Problem(g, terminals=[0, 2])
    assert len(p.get_alternative_solutions()) == 2
    assert not p.get_alternative_solutions(limit=1).exhausted
    assert not p.get_alternative_solutions(limit=0)
    for opts in (dict(relative_gap=-1), dict(min_edge_difference=0), dict(limit=-1)):
        with pytest.raises(ValueError):
            p.get_alternative_solutions(**opts)
    with pytest.raises(TypeError):
        Problem(g, terminals=[0, 2], budget=1).get_alternative_solutions()


def test_directed_free_root_and_infeasible_quota():
    g = nx.DiGraph([(0, 1), (2, 1)])
    nx.set_node_attributes(g, 1, "pop")
    p = Problem(g, node_limits={"pop": (2, None)})
    assert p.get_solution().objective == 1
    assert len(p.get_alternative_solutions()) == 2
    pool = Problem(g, node_limits={"pop": (3, None)}).get_alternative_solutions()
    assert pool.exhausted and not pool and pool.optimal_objective is None


def test_interrupted_baseline(monkeypatch):
    from steinerpy._selection_model import SelectionModel

    monkeypatch.setattr(SelectionModel, "solve", lambda *args: ("incomplete", False))
    p = Problem(nx.path_graph(3), terminals=[0, 2])
    pool = p.get_alternative_solutions()
    assert not pool and not pool.exhausted and pool.optimal_objective is None


def test_degree_cycle_and_conflicting_limits():
    g = nx.cycle_graph(3)
    p = Problem(g, terminals=[0, 1], degree_limits={v: (2, None) for v in g})
    assert len(p.get_solution().edges) == 3
    p = Problem(g, terminals=[0, 1], mandatory_edges=list(g.edges), hop_limit=2)
    assert not p.get_optimal_solutions()


@pytest.mark.parametrize("value", [-1, float("inf"), float("nan"), "bad"])
def test_invalid_coefficients(value):
    g = nx.path_graph(2)
    g.nodes[0]["p"] = value
    with pytest.raises(ValueError, match="node_limits"):
        Problem(g, node_limits={"p": (2, None)})


def test_alternative_pool_matches_simple_paths():
    g = nx.complete_graph(5)
    nx.set_edge_attributes(g, 1, "weight")
    g[0][4]["weight"] = 2
    pool = Problem(g, terminals=[0, 4]).get_alternative_solutions(
        limit=100, relative_gap=0.5
    )
    paths = {
        frozenset(frozenset(e) for e in zip(path, path[1:]))
        for path in nx.all_simple_paths(g, 0, 4)
        if nx.path_weight(g, path, "weight") <= 3
    }
    assert pool.exhausted
    assert {frozenset(map(frozenset, s.edges)) for s in pool} == paths


def test_disconnected_mandatory_edges_and_chained_implications():
    g = nx.Graph([(0, 1), (2, 3)])
    p = Problem(g, terminals=[0, 1], mandatory_edges=[(2, 3)])
    assert not p.get_optimal_solutions()
    g.add_edge(1, 2)
    p = Problem(
        g,
        terminals=[0, 1],
        dependencies=[
            (("edge", (1, 0)), ("node", 2)),
            (("node", 2), ("edge", (3, 2))),
            (("edge", (2, 3)), ("node", 1)),
        ],
    )
    assert len(p.get_solution().edges) == 3
