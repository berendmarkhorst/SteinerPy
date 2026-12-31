"""Worker payloads stay local to each map and results preserve input order."""

import os
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import networkx as nx
import pytest

from steinerpy._parallel import get_shared, pmap


def _distance_from_shared_graph(target):
    graph, root = get_shared()
    distance = nx.shortest_path_length(graph, root, target, weight="weight")
    return target, distance, os.getpid()


def test_pmap_process_workers_match_serial_results_and_release_shared_payload():
    graph = nx.path_graph(5)
    nx.set_edge_attributes(graph, 2, "weight")
    targets = [4, 0, 3, 2]
    expected = [(4, 6), (0, 2), (3, 4), (2, 2)]
    parent_pid = os.getpid()

    for jobs in (1, 2):
        results = pmap(
            _distance_from_shared_graph,
            targets,
            jobs=jobs,
            shared=(graph, 1),
            min_items=1,
        )
        assert [(target, distance) for target, distance, _ in results] == expected
        assert all((pid == parent_pid) == (jobs == 1) for _, _, pid in results)
        assert get_shared() is None


def test_serial_maps_in_concurrent_solves_keep_separate_payloads():
    barrier = Barrier(2, timeout=5)

    def read(_):
        barrier.wait()
        return get_shared()

    def solve(payload):
        return pmap(read, [0], jobs=1, shared=payload, min_items=1)

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(solve, ["a", "b"])) == [["a"], ["b"]]


def test_nested_serial_failure_restores_outer_payload():
    def fail(_):
        assert get_shared() == "inner"
        raise ValueError

    def outer(_):
        with pytest.raises(ValueError):
            pmap(fail, [0], jobs=2, shared="inner", min_items=2)
        return get_shared()

    assert pmap(outer, [0], jobs=1, shared="outer", min_items=1) == ["outer"]
    assert get_shared() is None
