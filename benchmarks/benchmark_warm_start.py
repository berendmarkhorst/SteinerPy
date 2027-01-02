"""Compare exact HiGHS solves with and without user-provided networks."""

import argparse
import csv
import logging
import math
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import networkx as nx

from steinerpy import Problem
from steinerpy import _warm_start, objects
from steinerpy._feature_composition import FeatureComposition


def upstream_arcs(instance, tree):
    """Reverse pysewer's drainage tree and attach the artificial source."""
    ids = {node: i for i, node in enumerate(instance.node_of)}
    return [(instance.root, ids[sink]) for sink in instance.sinks] + [
        (ids[v], ids[u]) for u, v in tree.edges
    ]


def station_rounds(path):
    """Freeze the same station penalties for each arm of the comparison."""
    from export_steiner_instances import build_case
    import pysewer
    from pysewer.steiner import build_instance

    case, graph, sinks = build_case(path)
    rounds = []

    def record(graph, sinks, strict):
        instance = build_instance(graph, sinks)
        started = perf_counter()
        tree = pysewer.rsph_tree(graph, sinks, strict=strict)
        arcs = upstream_arcs(instance, tree)
        prep = perf_counter() - started
        if rounds and instance.node_of != rounds[0][0].node_of:
            raise RuntimeError("The station loop changed routing node IDs.")
        rounds.append((instance, arcs, prep))
        return tree

    pysewer.route_and_design(graph, sinks, router=record, strict=True, max_iterations=3)
    return case["name"], rounds


def measure(graph, options, limit, start, prep=0.0):
    """Time the first checked start or the cold solve's public return."""
    first = None
    backend_cost = None
    run_model = objects.run_model

    def validated(original):
        def call(*args, **kwargs):
            nonlocal first
            result = original(*args, **kwargs)
            if first is None:
                first = perf_counter()
            return result

        return call

    def record_backend(*args, **kwargs):
        nonlocal backend_cost
        result = run_model(*args, **kwargs)
        backend_cost = result[2]
        return result

    with patch.object(
        _warm_start, "tree_start", validated(_warm_start.tree_start)
    ), patch.object(
        FeatureComposition, "decode", validated(FeatureComposition.decode)
    ), patch.object(
        objects, "run_model", record_backend
    ):
        began = perf_counter()
        problem = Problem(graph, **options)
        try:
            solution = problem.get_solution(
                time_limit=limit, threads=1, warm_start=start
            )
        except RuntimeError as error:
            if (
                start is not None
                or "stopped before finding a connectivity-valid" not in str(error)
            ):
                raise
            solution = None
        ended = perf_counter()

    if start is not None and first is None:
        raise AssertionError("Warm start validation was not observed.")
    total = prep + (ended - began)
    first_s = prep + (first - began) if first is not None else total
    fallback = "none"
    if solution is None:
        first_s = None
        fallback = "missing"
    elif start is not None and (
        limit == 0
        or (backend_cost is not None and backend_cost > solution.objective + 1e-6)
    ):
        fallback = "retained"
    return solution, dict(
        prep_s=prep,
        first_s=first_s,
        total_s=total,
        objective=solution.objective if solution else None,
        gap=solution.gap if solution else None,
        fallback=fallback,
    )


def routing_cost(instance, edges):
    tree = nx.DiGraph()
    tree.add_node(instance.root)
    tree.add_edges_from(edges)
    reached = nx.descendants(tree, instance.root) | {instance.root}
    assert reached == set(tree) and reached.issuperset(instance.terminals)
    assert tree.number_of_edges() == len(edges)
    return sum(instance.graph.edges[e]["weight"] for e in edges)


def replay(case, rounds, limit):
    previous = None
    for i, (instance, arcs, prep) in enumerate(rounds, 1):
        options = dict(root=instance.root, terminals=instance.terminals)
        arms = [("cold", None, 0), ("rsph", arcs, prep)]
        if previous is not None:
            arms.append(("previous", previous, 0))
        # Alternate order and initialize the reuse chain with the first RSPH solve.
        if i % 2 == 0:
            arms.reverse()
        for arm, start, seconds in arms:
            solution, row = measure(instance.graph, options, limit, start, seconds)
            initial = None
            if start is not None:
                initial = routing_cost(instance, arcs if arm == "rsph" else start.edges)
                assert solution.objective <= initial + 1e-6
            if solution:
                assert math.isclose(
                    routing_cost(instance, solution.edges), solution.objective
                )
            if arm == "previous" or (arm == "rsph" and i == 1):
                previous = solution
            yield dict(
                case=case, round=i, limit_s=limit, arm=arm, initial=initial, **row
            )


def variants():
    graph = nx.path_graph(23)
    nx.set_edge_attributes(graph, 2, "weight")
    graph.add_weighted_edges_from((0, t, 3) for t in range(2, 23, 2))
    terminals = list(range(0, 23, 2))
    path = [(u, u + 1) for u in range(22)]
    cases = {
        "undirected": dict(terminals=terminals, preprocess=False),
        "directed": dict(terminals=terminals[1:], root=0),
        "budget": dict(terminals=terminals, budget=20, preprocess=False),
        "group": dict(groups=[[0], [5, 6], [12, 13], [22]]),
        "prize": dict(
            variant="prize_collecting",
            terminals=terminals,
            penalty_cost=0,
            pc_transform=True,
            node_prizes=dict.fromkeys(terminals, 5),
        ),
        "node_weighted": dict(
            variant="node_weighted",
            terminals=[0, 22],
            node_weights=dict.fromkeys(graph, 1),
        ),
    }
    for name, options in cases.items():
        network = graph.to_directed() if name == "directed" else graph
        for arm, start in [
            ("cold", None),
            ("path", path[:10] if name == "budget" else path),
        ]:
            solution, row = measure(network, options, 10, start)
            assert solution and solution.gap == 0
            if start is None:
                expected = solution.objective
            else:
                assert math.isclose(expected, solution.objective)
            yield dict(case=name, round=1, limit_s=10, arm=arm, initial=None, **row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path, nargs="*", help="pysewer case.yaml files")
    parser.add_argument("--limits", nargs="+", type=float, default=[1, 60])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    logging.disable(logging.INFO)
    rows = list(variants())
    for path in args.cases:
        case, rounds = station_rounds(path)
        for limit in args.limits:
            rows.extend(replay(case, rounds, limit))
            print(case, limit, flush=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
