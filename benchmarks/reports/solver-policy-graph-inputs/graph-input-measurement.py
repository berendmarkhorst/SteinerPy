"""Measure graph-representation storage, not solver RSS or runtime.

Run with the same interpreter as SteinerPy:
    python3 benchmarks/reports/solver-policy-graph-inputs/graph-input-measurement.py

Outputs graph-input-measurement.json beside this script. All graph versions describe
the same weighted undirected graph. NetworkX is measured with tracemalloc after
imports; array versions report numeric payload nbytes. Comparison excludes
solver models, imports, labels/mappings, Python array wrappers, and conversion
temporaries. It must not be interpreted as measured end-to-end solver savings.
"""

import gc
import json
import platform
from pathlib import Path
import sys
import tracemalloc

import networkx as nx
import numpy as np
import scipy
from scipy.sparse import csr_matrix


def main():
    n = 50_000
    tracemalloc.start()
    graph = nx.Graph()
    graph.add_nodes_from(range(n))
    for u in range(n):
        graph.add_edge(u, (u + 1) % n, weight=1.0)
        graph.add_edge(u, (u + 97) % n, weight=1.0)
    gc.collect()
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    tails = np.repeat(np.arange(n, dtype=np.int32), 2)
    heads = np.column_stack(
        ((np.arange(n, dtype=np.int32) + 1) % n,
         (np.arange(n, dtype=np.int32) + 97) % n)
    ).reshape(-1)
    costs = np.ones(2 * n, dtype=np.float64)
    adjacency = csr_matrix(
        (np.concatenate((costs, costs)),
         (np.concatenate((tails, heads)), np.concatenate((heads, tails)))),
        shape=(n, n),
    )
    assert graph.number_of_edges() == len(costs) == 2 * n
    assert adjacency.nnz == 2 * graph.number_of_edges()
    assert (adjacency != adjacency.T).nnz == 0

    result = {
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "networkx": nx.__version__,
            "scipy": scipy.__version__,
            "numpy": np.__version__,
        },
        "graph": {
            "nodes": n,
            "undirected_edges": graph.number_of_edges(),
            "construction": "For every u, add (u,(u+1)%n) and (u,(u+97)%n), weight 1.0",
        },
        "networkx": {
            "metric": "tracemalloc live allocations after imports and gc",
            "live_bytes": current,
            "peak_bytes": peak,
            "live_MiB": current / 2**20,
        },
        "edge_arrays": {
            "metric": "sum of ndarray.nbytes for tails, heads, costs",
            "payload_bytes": sum(x.nbytes for x in (tails, heads, costs)),
            "payload_MiB": sum(x.nbytes for x in (tails, heads, costs)) / 2**20,
            "index_dtype": str(tails.dtype),
            "cost_dtype": str(costs.dtype),
        },
        "symmetric_csr": {
            "metric": "sum of nbytes for data, indices, indptr",
            "payload_bytes": sum(x.nbytes for x in (adjacency.data, adjacency.indices, adjacency.indptr)),
            "payload_MiB": sum(x.nbytes for x in (adjacency.data, adjacency.indices, adjacency.indptr)) / 2**20,
            "index_dtype": str(adjacency.indices.dtype),
            "cost_dtype": str(adjacency.data.dtype),
        },
        "limitations": "Representation-only comparison; not RSS, runtime, or solver savings. Excludes imports, solver models, label mappings, array wrapper overhead, and conversion temporaries.",
    }
    output = Path(__file__).with_suffix(".json")
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
