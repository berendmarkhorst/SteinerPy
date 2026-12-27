"""Compare pruning kernels and full cleanup with a separate baseline checkout.

Run from any directory with --baseline /path/to/unchanged/main.
The path diagnostic isolates pruning; it is not an end-to-end solver speedup.
"""

import argparse
import json
from pathlib import Path
import platform
import random
import runpy
import statistics
import sys
import time

import networkx as nx

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from steinerpy.pc_transform import _strong_prune_tree, refine_pcstp_tree


def leaf_prune(tree, prizes):
    # The former cleanup's pruning loop; input is a private copy for both kernels.
    changed = True
    while changed:
        changed = False
        for v in list(tree):
            if tree.degree(v) == 1:
                u = next(iter(tree[v]))
                if prizes.get(v, 0) < tree[u][v].get("weight", 1) - 1e-12:
                    tree.remove_node(v)
                    changed = True
    return list(tree.edges), list(tree)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    args = parser.parse_args()
    old_refine = runpy.run_path(str(args.baseline / "steinerpy/pc_transform.py"))[
        "refine_pcstp_tree"
    ]
    kernels = []
    for n in (1000, 2000, 4000):
        graph = nx.path_graph(n)
        prizes = {0: n + 1}
        for name, function in (("leaf", leaf_prune), ("strong", _strong_prune_tree)):
            times = []
            for _ in range(3):
                tree = graph.copy()
                start = time.perf_counter()
                edges, nodes = function(tree, prizes)
                times.append(time.perf_counter() - start)
                assert edges == [] and nodes == [0]
            kernels.append({"nodes": n, "kernel": name, "seconds": times,
                            "median_seconds": statistics.median(times)})
    cases = []
    for seed in range(32):
        rng = random.Random(seed)
        graph = nx.path_graph(30)
        graph.add_edges_from(rng.sample(list(nx.non_edges(graph)), 45))
        for u, v in graph.edges:
            graph[u][v]["weight"] = rng.randint(1, 12)
        prizes = {v: rng.randint(0, 12) for v in graph}
        tree = nx.minimum_spanning_tree(graph)
        initial = sum(d["weight"] for _, _, d in tree.edges(data=True))
        row = {"seed": seed, "initial_objective": initial}
        for name, function in (("leaf", old_refine), ("strong", refine_pcstp_tree)):
            start = time.perf_counter()
            edges, nodes, objective = function(graph, list(tree.edges), list(tree), prizes)
            row[name] = {"objective": objective, "seconds": time.perf_counter() - start}
            assert objective <= initial
            assert objective == (sum(graph[u][v]["weight"] for u, v in edges)
                                 + sum(prizes[v] for v in graph if v not in nodes))
            assert len(edges) == max(0, len(nodes) - 1)
            if edges:
                assert nx.is_tree(graph.edge_subgraph(edges))
        cases.append(row)
    result = {"python": sys.version.split()[0], "networkx": nx.__version__,
              "platform": platform.platform(), "kernel_path": kernels,
              "full_cleanup_random": cases}
    output = Path(__file__).with_name("results.json")
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"kernel_path": kernels,
                      "improved": sum(r["strong"]["objective"] < r["leaf"]["objective"] for r in cases),
                      "equal": sum(r["strong"]["objective"] == r["leaf"]["objective"] for r in cases),
                      "worse": sum(r["strong"]["objective"] > r["leaf"]["objective"] for r in cases)}, indent=2))


if __name__ == "__main__":
    main()
