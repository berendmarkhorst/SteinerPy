"""Serial, repeated PCST timings including construction and original-space checks.

Run against an exported baseline with --source, then the candidate with and
without --contract. No import/startup time is included in the measurements.
"""

import argparse
import json
import logging
from pathlib import Path
import platform
import random
import sys
from time import perf_counter


def instance(size, seed, virtual):
    import networkx as nx

    rng = random.Random(seed)
    graph = nx.Graph()
    graph.add_nodes_from(range(size))
    prizes = {v: rng.randrange(8, 15) for v in graph}
    for v in range(size - 1):
        if virtual and v % 5 != 4:
            node = size + v
            graph.add_edge(v, node, weight=0)
            graph.add_edge(node, v + 1, weight=0)
            prizes[node] = rng.randrange(1, 5)
        else:
            graph.add_edge(v, v + 1, weight=rng.randrange(1, 6))
    for _ in range(size * 2):
        u, v = rng.sample(range(size), 2)
        if not graph.has_edge(u, v):
            graph.add_edge(u, v, weight=rng.randrange(3, 10))
    return graph, prizes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--label", required=True)
    parser.add_argument("--contract", action="store_true")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--sizes", type=int, nargs="+", default=[20, 40, 80])
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 19, 41])
    parser.add_argument("--time-limit", type=float, default=10)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.source.resolve()))
    import networkx as nx
    import highspy
    from steinerpy import PrizeCollectingProblem

    logging.disable(logging.CRITICAL)
    rows = []
    for size in args.sizes:
        for seed in args.seeds:
            for virtual in (False, True):
                graph, prizes = instance(size, seed, virtual)
                for repetition in range(-1, args.repeat):
                    started = perf_counter()
                    problem = PrizeCollectingProblem(
                        graph.copy(), [[0]], dict(prizes), penalty_cost=0,
                        contract_zero_cost=args.contract,
                    )
                    solution = problem.get_solution(pc_transform=True, time_limit=args.time_limit, threads=1)
                    elapsed = perf_counter() - started
                    selected = nx.Graph()
                    selected.add_nodes_from(solution.selected_nodes)
                    selected.add_edges_from(solution.edges)
                    assert set(selected) == set(solution.selected_nodes)
                    assert all(graph.has_edge(*e) for e in solution.edges)
                    assert not selected or nx.is_tree(selected)
                    cost = sum(graph.edges[e]["weight"] for e in solution.edges)
                    prize = sum(prizes[v] for v in selected)
                    assert abs(solution.objective - (cost + sum(prizes.values()) - prize)) < 1e-6
                    assert abs(solution.edge_cost - cost) < 1e-6
                    assert abs(solution.total_prize - prize) < 1e-6
                    if repetition >= 0:
                        rows.append(dict(
                            label=args.label, size=size, seed=seed, virtual=virtual,
                            nodes=len(graph), edges=graph.number_of_edges(),
                            repetition=repetition, seconds=elapsed,
                            objective=solution.objective, gap=solution.gap,
                        ))
                print(f"{args.label}: size={size} seed={seed} virtual={virtual} objective={solution.objective} gap={solution.gap} seconds={elapsed:.4f}", flush=True)
    result = dict(
        platform=platform.platform(), python=sys.version, networkx=nx.__version__,
        highs=highspy.Highs().version(), threads=1, warmups=1, rows=rows,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
