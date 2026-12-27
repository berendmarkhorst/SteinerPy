"""Compare exact and first-feasible latency, with original-space validation."""

import argparse
import json
import logging
from pathlib import Path
import platform
import random
import sys
from time import perf_counter


def instance(kind, size, seed):
    import networkx as nx
    from steinerpy import Problem, SteinerProblem, GroupSteinerProblem

    rng = random.Random(seed)
    graph = nx.cycle_graph(size)
    graph.add_edges_from(rng.sample(range(size), 2) for _ in range(size * 2))
    nx.set_edge_attributes(graph, {e: rng.randint(1, 15) for e in graph.edges}, "weight")
    terminals = list(range(0, size, 4))
    costs = {v: rng.randint(1, 6) for v in graph}
    prizes = {v: rng.randint(1, 15) for v in graph}
    groups = [list(range(v, v + 3)) for v in range(0, size - 2, 4)]
    budget = sum(costs.values()) // 3
    if kind == "degree":
        problem = SteinerProblem(graph, [terminals], max_degree=3, preprocess=False)
    elif kind == "groups":
        problem = GroupSteinerProblem(graph, groups)
    elif kind == "node_costs":
        problem = Problem(graph, terminals=terminals, node_costs=costs, max_degree=3)
    else:
        problem = Problem(graph, terminals=[0], node_weights=prizes,
                          node_costs=costs, node_budget=budget)

    def validate(solution):
        selected = nx.Graph()
        selected.add_edges_from(solution.edges)
        selected.add_nodes_from(getattr(solution, "selected_nodes", []))
        assert all(graph.has_edge(*e) for e in solution.edges)
        assert nx.is_connected(selected)
        if kind == "retrieval":
            assert 0 in selected
            assert sum(costs[v] for v in selected) <= budget
            objective = sum(prizes[v] for v in selected)
        else:
            if kind == "groups":
                assert all(set(g) & set(selected) for g in groups)
            else:
                assert set(terminals) <= set(selected)
                assert max(dict(selected.degree()).values()) <= 3
            objective = sum(graph.edges[e]["weight"] for e in solution.edges)
            if kind == "node_costs":
                objective += sum(costs[v] for v in selected)
        assert abs(objective - solution.objective) < 1e-6

    return problem, validate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--sizes", type=int, nargs="+", default=[18, 30])
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 19])
    parser.add_argument("--time-limit", type=float, default=10)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.source.resolve()))
    import highspy
    import networkx as nx
    logging.disable(logging.CRITICAL)
    rows = []
    for kind in ("degree", "groups", "node_costs", "retrieval"):
        for size in args.sizes:
            for seed in args.seeds:
                # Alternate mode order to reduce drift bias across fixtures.
                for exact in ((True, False) if seed == args.seeds[0] else (False, True)):
                    for repetition in range(-1, args.repeat):
                        started = perf_counter()
                        problem, validate = instance(kind, size, seed)
                        solution = problem.get_solution(exact=exact, time_limit=args.time_limit, threads=1)
                        elapsed = perf_counter() - started
                        validate(solution)
                        if repetition >= 0:
                            rows.append(dict(kind=kind, size=size, seed=seed, exact=exact,
                                             repetition=repetition, seconds=elapsed,
                                             objective=solution.objective, gap=solution.gap))
                    print(f"{kind} n={size} seed={seed} exact={exact}: "
                          f"{elapsed:.4f}s objective={solution.objective:g} gap={solution.gap}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(platform=platform.platform(), python=sys.version,
                                         networkx=nx.__version__, highs=highspy.Highs().version(),
                                         warmups=1, threads=1, rows=rows), indent=2) + "\n")


if __name__ == "__main__":
    main()
