"""The station replay must work without installing pysewer's GIS stack."""

import math
from types import SimpleNamespace

import networkx as nx

from benchmarks.benchmark_warm_start import replay, upstream_arcs


def test_replay_reprices_the_previous_tree_and_counts_timeouts():
    def snapshot(weight):
        graph = nx.DiGraph()
        graph.add_weighted_edges_from([(3, 0, 0), (0, 1, weight), (1, 2, 1)])
        return SimpleNamespace(
            graph=graph,
            root=3,
            terminals=[2],
            node_of=["sink", "road", "house"],
            sinks=["sink"],
        )

    original = snapshot(1)
    tree = nx.DiGraph([("house", "road"), ("road", "sink")])
    arcs = upstream_arcs(original, tree)
    assert set(arcs) == {(3, 0), (0, 1), (1, 2)}
    rounds = [(original, arcs, 0.1), (snapshot(201), arcs, 0.2)]
    rows = list(replay("test", rounds, limit=0))
    assert len(rows) == 5
    for row in rows:
        if row["arm"] == "cold":
            assert row["fallback"] == "missing" and row["first_s"] is None
        else:
            assert row["fallback"] == "retained" and math.isinf(row["gap"])
            assert row["prep_s"] <= row["first_s"] <= row["total_s"]
            assert (
                row["objective"] == row["initial"] == (2 if row["round"] == 1 else 202)
            )
