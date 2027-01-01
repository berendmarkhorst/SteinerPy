"""Profile public solves in fresh processes. Run with python -m benchmarks.profiling.profile_variants."""

import argparse
import cProfile
import gc
import json
import logging
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
from time import perf_counter

from benchmarks.benchmark_dispatch import peak_rss_mb
from benchmarks.profile_composition import make_case


def cases(size=None):
    import networkx as nx
    from steinerpy import Problem

    graph, _ = make_case("groups")
    directed = graph.to_directed()
    terminals = [0, 4, 8, 12, 16, 20]
    groups = [[n, n + 1] for n in terminals]
    prizes = {n: 5 + n % 7 for n in terminals}
    costs = {n: 1 + n % 3 for n in graph}
    rewards = {n: prizes.get(n, -1) for n in graph}
    options = {
        "steiner": dict(terminals=terminals),
        "directed": dict(root=0, terminals=terminals[1:]),
        "group": dict(groups=groups),
        "directed_group": dict(root=0, groups=groups[1:]),
        "partial_terminal": dict(terminals=terminals, partial_terminals=[4, 8]),
        "full_terminal": dict(terminals=terminals),
        "hop_constrained": dict(root=0, terminals=terminals[1:], hop_limit=10),
        "prize_collecting": dict(terminals=terminals, node_prizes=prizes),
        "directed_prize_collecting": dict(root=0, node_prizes=prizes),
        "node_weighted": dict(terminals=terminals, node_weights=costs),
        "max_weight_connected": dict(root=0, node_weights=rewards),
        "budgeted_max_weight_connected": dict(
            root=0, node_weights=rewards, node_costs=costs, node_budget=12
        ),
        "rectilinear": dict(points=[(n, n * 7 % 11) for n in range(10)]),
    }
    assert set(options) == set(Problem.variants)
    for name, kwargs in options.items():
        kwargs["variant"] = name
        if name != "rectilinear":
            is_directed = name.startswith("directed") or name == "hop_constrained"
            kwargs["graph"] = directed if is_directed else graph
        yield name, kwargs
    yield "forest", dict(graph=graph, terminals=[terminals[:3], terminals[3:]])
    yield "degree", dict(
        graph=graph, terminals=terminals, max_degree=3, preprocess=False
    )
    yield "budget", dict(graph=graph, terminals=terminals, budget=13, preprocess=False)
    yield "pc-transform", dict(
        graph=graph,
        variant="prize_collecting",
        terminals=[0],
        node_prizes=prizes,
        penalty_cost=0,
        pc_transform=True,
    )
    for name in ("groups", "prize-forest", "coverage-feasible", "signed-rewards"):
        g, kwargs = make_case(name)
        yield name, dict(graph=g, **kwargs)

    # Larger easy instances expose overhead hidden by branch-and-bound on small graphs.
    star = nx.star_graph(size - 1 if size else 1000)
    nx.set_edge_attributes(star, 1, "weight")
    yield "large-budget", dict(
        graph=star, terminals=terminals, budget=4, preprocess=False
    )
    yield "large-node", dict(
        graph=star,
        variant="node_weighted",
        terminals=terminals,
        node_weights=dict.fromkeys(star, 1),
    )
    n = size or 400
    g = nx.watts_strogatz_graph(n, 6, 0.35, seed=44)
    rng = random.Random(44)
    for e in g.edges:
        g.edges[e]["weight"] = rng.randrange(1, 21)
    yield "few-terminals", dict(graph=g, terminals=list(range(11)), preprocess=False)
    targets = list(range(2, n, 2))
    directed = g.to_directed()
    yield "many-terminals", dict(graph=directed, root=0, terminals=targets)
    if size:
        yield "large-tree", dict(
            graph=g, terminals=list(range(n // 10)), preprocess=False
        )
        yield "large-group", dict(
            graph=directed,
            root=0,
            variant="directed_group",
            groups=[[v, v + 1] for v in targets if v + 1 < n],
        )
        yield "large-prizes", dict(
            graph=directed,
            root=0,
            variant="directed_prize_collecting",
            node_prizes={t: 7 + t % 11 for t in targets},
        )


def measure(name, inputs, args):
    from steinerpy import Problem

    def solve():
        return Problem(**inputs).get_solution(
            threads=args.threads,
            time_limit=10,
            exact=not args.feasible,
            solver=args.solver,
        )

    logging.disable(logging.CRITICAL)
    reference = solve()
    assert math.isfinite(reference.objective) and (args.feasible or reference.gap == 0)
    peak = peak_rss_mb()
    times = []
    for _ in range(args.repeats):
        gc.collect()  # Release cycles from earlier solver instances before timing.
        start = perf_counter()
        solution = solve()
        times.append(1000 * (perf_counter() - start))
        assert (solution.objective, solution.gap) == (
            reference.objective,
            reference.gap,
        )
        assert getattr(solution, "total_cost", None) == getattr(
            reference, "total_cost", None
        )
    row = dict(
        case=name,
        solver=args.solver,
        threads=args.threads,
        exact=not args.feasible,
        nodes=len(inputs["graph"]) if "graph" in inputs else None,
        objective=reference.objective,
        gap=reference.gap if math.isfinite(reference.gap) else None,
        median_ms=statistics.median(times),
        peak_mib=peak,
    )
    if hasattr(reference, "total_cost"):
        row["total_cost"] = reference.total_cost
    if args.profiles:
        args.profiles.mkdir(parents=True, exist_ok=True)
        profiler = cProfile.Profile()
        profiler.runcall(solve)
        profiler.dump_stats(str(args.profiles / (name + ".prof")))
    print(json.dumps(row), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", default=".")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--profiles", type=Path)
    parser.add_argument("--feasible", action="store_true")
    parser.add_argument("--solver", choices=("highs", "gurobi"), default="highs")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--case", help="Case name, SteinLib .stp or PACE .gr file")
    parser.add_argument(
        "--size",
        type=int,
        help="Override the synthetic star or Watts-Strogatz node count",
    )
    args = parser.parse_args()
    source = Path(args.source_root).resolve()
    if not (source / "steinerpy" / "__init__.py").is_file():
        parser.error("--source-root must contain steinerpy")
    sys.path.insert(0, str(source))
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.size is not None:
        scalable = (
            "large-node",
            "large-budget",
            "few-terminals",
            "many-terminals",
            "large-tree",
            "large-group",
            "large-prizes",
        )
        if args.size < 21 or args.case not in scalable:
            parser.error(
                "--size requires at least 21 nodes and one of " + ", ".join(scalable)
            )
    if args.case and args.case.endswith((".stp", ".gr")):
        from benchmarks.stp_parser import read_stp

        graph, groups = read_stp(args.case)
        measure(Path(args.case).stem, dict(graph=graph, terminal_groups=groups), args)
        return
    if args.case:
        for name, inputs in cases(args.size):
            if name == args.case:
                measure(name, inputs, args)
                return
        parser.error(f"unknown case {args.case!r}")
    for name, _ in cases():
        subprocess.run(
            [sys.executable, "-m", __spec__.name, *sys.argv[1:], "--case", name],
            check=True,
            timeout=120,
            env=dict(os.environ, PYTHONHASHSEED="0", STEINERPY_THREADS="1"),
        )


if __name__ == "__main__":
    main()
