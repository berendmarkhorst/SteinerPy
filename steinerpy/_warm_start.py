"""Original-graph selections for exact single-solution solves."""

import math
import warnings

import highspy as hp
import networkx as nx
import numpy as np

from ._problem_spec import terminal_penalty_keys


def selections(graph, warm_start, roots):
    """Return unique original edges in model order and all selected vertices."""
    from .objects import Solution

    if graph.is_multigraph() or nx.number_of_selfloops(graph):
        raise ValueError("warm_start requires a simple graph without loops.")
    nodes = set(roots)
    if isinstance(warm_start, Solution):
        nodes.update(getattr(warm_start, "selected_nodes", ()))
        edges = warm_start.edges
    elif isinstance(warm_start, nx.Graph):
        if (
            warm_start.is_multigraph()
            or warm_start.is_directed() != graph.is_directed()
        ):
            raise ValueError(
                "warm_start must match the graph's direction and be simple."
            )
        nodes.update(warm_start)
        edges = warm_start.edges
    else:
        if isinstance(warm_start, (str, bytes)):
            raise TypeError("warm_start must be an edge iterable, Solution or graph.")
        try:
            edges = iter(warm_start)
        except TypeError as exc:
            raise TypeError(
                "warm_start must be an edge iterable, Solution or graph."
            ) from exc

    chosen = set()
    for edge in edges:
        try:
            if isinstance(edge, (str, bytes)):
                raise ValueError
            u, v = edge
            chosen.add((u, v))
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Invalid warm_start edge pair {edge!r}.") from exc
        if not graph.has_edge(u, v):
            raise ValueError(f"Unknown or forbidden warm_start edge {(u, v)!r}.")
        nodes.update((u, v))
        if not graph.is_directed():
            chosen.add((v, u))
    if any(n not in graph for n in nodes):
        raise ValueError("warm_start contains an unknown node.")
    return [e for e in graph.edges if e in chosen], [n for n in graph if n in nodes]


def _forest(problem, edges, nodes, *, optional=False, prizes=None):
    """Orient a spanning tree per component and prune unused branches."""
    graph = nx.DiGraph() if problem.graph.is_directed() else nx.Graph()
    graph.add_nodes_from(nodes)
    graph.add_edges_from(edges)
    if problem.max_degree is not None and any(
        d > problem.max_degree for _, d in graph.degree()
    ):
        raise ValueError("warm_start exceeds max_degree.")
    if problem.hop_limit is not None and len(edges) > problem.hop_limit:
        raise ValueError("warm_start exceeds hop_limit.")
    component = {}
    tree = []
    for root in problem.roots:
        if root not in component:
            component[root] = root
            for u, v in nx.bfs_edges(graph, root):
                component[v] = root
                tree.append((u, v))
    if len(component) != len(nodes):
        raise ValueError("warm_start contains nodes disconnected from all roots.")
    keep = set()
    for group in problem.terminal_groups:
        for t in group:
            if component.get(t) == component[group[0]]:
                keep.add(t)
            elif not optional:
                raise ValueError(f"warm_start does not connect terminal {t!r}.")
    result = []
    gain = {}
    branch = {}
    for u, v in reversed(tree):
        if v in keep:
            result.append((u, v))
            keep.add(u)
        elif prizes and not graph.is_directed():
            # One extra path may enter the root without making a Steiner point a sink.
            cost = problem.graph.edges[u, v].get(problem.weight, 1)
            value = max(0, prizes.get(v, 0)) + gain.get(v, 0) - cost
            if value > gain.get(u, 0):
                gain[u], branch[u] = value, v
    for root in branch:
        if component[root] != root:
            continue
        while root in branch:
            result.append((branch[root], root))
            root = branch[root]
    result.reverse()
    return result


def tree_start(problem, warm_start, *, prizes=None):
    """Validate original constraints before removing redundant arcs."""
    edges, nodes = selections(problem.graph, warm_start, problem.roots)
    costs = [problem.graph.edges[e].get(problem.weight, 1) for e in edges]
    if any(c < 0 for c in costs) or not math.isfinite(sum(costs)):
        raise ValueError("warm_start needs finite, nonnegative costs.")
    if problem.budget is not None and sum(costs) > problem.budget + 1e-7:
        raise ValueError("warm_start exceeds the edge budget.")
    tree = _forest(
        problem, edges, nodes, optional=problem.budget is not None, prizes=prizes
    )
    if problem.budget is not None:
        return tree, budget_solution(problem, tree, 0).objective
    return tree, sum(problem.graph.edges[e].get(problem.weight, 1) for e in tree)


def budget_solution(problem, edges, runtime):
    """Count each terminal requirement relative to its own root."""
    from .objects import BudgetSolution

    graph = nx.DiGraph() if problem.graph.is_directed() else nx.Graph()
    graph.add_nodes_from(problem.roots)
    graph.add_edges_from(edges)
    missed = {}
    groups = problem.terminal_groups
    for group, keys in zip(groups, terminal_penalty_keys(groups)):
        reached = nx.descendants(graph, group[0]) | {group[0]}
        missed.update({key: 1 for key, t in zip(keys, group) if t not in reached})
    total = sum(map(len, groups))
    return BudgetSolution(
        gap=math.inf,
        runtime=runtime,
        objective=total - len(missed),
        selected_edges=edges,
        connected_terminals=total - len(missed),
        total_terminals=total,
        penalties=missed,
    )


def spanning_selection(strategy, result):
    """Keep the selected vertices, dropping cycles only for tree formulations."""
    spec = strategy.spec
    edges, nodes = result[:2]
    if (
        not edges
        or (len(strategy.roots) <= 1 and len(edges) < len(nodes))
        or spec.edge_limits
        or spec.degree_limits
        or spec.mandatory_edges
        or spec.dependencies
    ):
        return result
    selected = spec.graph.edge_subgraph(edges)
    if selected.is_directed():
        if len(strategy.roots) > 1:
            return result
        root = strategy.choice_root
        if root is None:
            # decode already checked that there is a unique source component.
            components = nx.condensation(selected)
            source = next(n for n, d in components.in_degree() if d == 0)
            root = next(iter(components.nodes[source]["members"]))
        tree = list(nx.bfs_edges(selected, root))
    else:
        keep = {
            frozenset(e)
            for e in nx.minimum_spanning_edges(selected, weight=spec.weight, data=False)
        }
        tree = [e for e in edges if frozenset(e) in keep]
    if len(tree) == len(edges):
        return result
    return strategy.decode(tree, nodes)


def classic_prize_solution(problem, warm_start, time_limit, log_file, solver, threads):
    """Solve classic prize or signed-weight objectives without artificial SAP arcs."""
    from ._feature_composition import FeatureComposition
    from ._problem_spec import ProblemSpec
    from .objects import MaxWeightConnectedSubgraph, PrizeCollectingSolution

    graph = problem.original_graph
    if graph.is_multigraph():
        raise ValueError("warm_start requires a simple graph.")
    signed = isinstance(problem, MaxWeightConnectedSubgraph)
    if signed:
        # Edge attributes supply topology only, even when they are nonnumeric.
        topology = nx.Graph()
        topology.add_nodes_from(graph)
        topology.add_edges_from(graph.edges, weight=0)
        spec = ProblemSpec(topology, node_weights=problem._mwcs_node_weights)
    else:
        spec = ProblemSpec(
            graph,
            root=getattr(problem, "pc_root", None),
            weight=problem.weight,
            node_prizes={n: problem.node_prizes.get(n, 0) for n in graph},
        )
    problem.cut_stats = {}
    result = FeatureComposition(spec, require_nonempty=signed).get_solution(
        time_limit, log_file, solver, threads, warm_start=warm_start
    )
    return PrizeCollectingSolution(
        gap=result.gap,
        runtime=result.runtime,
        objective=result.objective,
        selected_edges=result.edges,
        selected_nodes=result.selected_nodes,
        total_prize=sum(problem.node_prizes.get(n, 0) for n in result.selected_nodes),
        edge_cost=result.total_cost,
    )


def native_prize_start(problem, warm_start):
    """Price a feasible network in the legacy penalty or node-budget model."""
    from ._objective import ObjectiveSpec
    from .mathematical_model import _mwcsb_candidate_feasible
    from .objects import BudgetedMaxWeightConnectedSubgraph, PrizeCollectingSolution

    graph = problem.graph
    if isinstance(problem, BudgetedMaxWeightConnectedSubgraph):
        edges, nodes = selections(graph, warm_start, problem.roots)
        if not _mwcsb_candidate_feasible(problem, edges, nodes):
            raise ValueError("warm_start must be connected and respect node_budget.")
        # The native model permits leaves only at positive nodes and the root.
        edges = _forest(problem, edges, nodes, optional=True)
        coefficients = ObjectiveSpec.from_node_weights(
            graph, problem._mwcs_node_weights
        )
        cost = 0
    else:
        # The legacy flow model still requires a path to each group terminal.
        if problem.budget is not None:
            raise TypeError("The legacy penalty model does not support edge budgets.")
        edges, cost = tree_start(problem, warm_start, prizes=problem.node_prizes)
        coefficients = ObjectiveSpec.from_prizes(
            graph,
            problem.node_prizes,
            problem.weight,
            penalty_cost=problem.penalty_cost,
        )
    selected = set(problem.roots).union(*edges)
    nodes = [n for n in graph if n in selected]
    value = coefficients.value(edges, nodes)
    if not math.isfinite(value):
        raise ValueError("warm_start objective must be finite.")
    return PrizeCollectingSolution(
        gap=math.inf,
        runtime=0,
        objective=value,
        selected_edges=edges,
        selected_nodes=nodes,
        edge_cost=cost,
        total_prize=sum(problem.node_prizes.get(n, 0) for n in nodes),
    )


def prize_assignments(start, x, node_vars, *, directed=False):
    """Leave auxiliary variables to the native prize model."""
    edges = set(start.edges)
    nodes = set(start.selected_nodes)
    for edge, var in x.items():
        yield var, int(edge in edges or (not directed and edge[::-1] in edges))
    for node, var in node_vars.items():
        yield var, int(node in nodes)


def retain_start(start, status, runtime, value, *, maximize=False):
    """Keep a better fallback, checking it against any reported proof."""
    better = start.objective > value if maximize else start.objective < value
    if status == "infeasible" or (
        status == "optimal"
        and better
        and not math.isclose(start.objective, value, rel_tol=1e-8, abs_tol=1e-7)
    ):
        raise RuntimeError("Solver result contradicts a feasible warm_start.")
    if status == "incomplete" and better:
        start.runtime = runtime
        return True
    return False


def apply_start(model, solver, assignments):
    """Submit binary hints without fixing columns or relying on acceptance."""
    errors = (RuntimeError, ValueError, TypeError)
    if solver == "highs":
        values = {var.index: value for var, value in assignments}
    else:
        from gurobipy import GurobiError

        errors += (GurobiError,)
    try:
        if solver == "highs":
            status = model.setSolution(
                len(values),
                np.fromiter(values, dtype=np.int32),
                np.fromiter(values.values(), dtype=np.float64),
            )
            if status != hp.HighsStatus.kOk:
                raise RuntimeError(str(status))
        else:
            for var, value in assignments:
                var.Start = value
    except errors as exc:
        warnings.warn(f"{solver} rejected the warm start: {exc}", RuntimeWarning)
        return False
    return True
