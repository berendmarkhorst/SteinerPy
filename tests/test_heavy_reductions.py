"""Tests for the heavy edge-deletion reductions (Special Distance / long-edge).

These complement ``test_graph_reducer.py`` (degree-1/2 structural reductions).
The reductions only *delete* edges that are provably in no optimal solution, so
the defining property we test is: **the optimum is preserved**. We verify this
both on hand-built instances and by fuzzing against a brute-force exact solver.

References:
  Rehfeldt & Koch, "Implications, conflicts, and reductions for Steiner trees",
  Math. Programming B 197 (2023) — Special Distance test (Theorem 1).
  Ljubic, "Solving Steiner trees: recent advances...", Networks 77 (2021), Sec. 4.
"""

import random
from itertools import combinations, product

import networkx as nx
import pytest

from steinerpy.graph_reducer import (
    OrderedSet,
    special_distance_deletions,
    long_edge_deletions,
    heavy_edge_deletions,
    preprocess_graph,
    map_solution_to_original,
    _voronoi,
    _voronoi2,
    _mehlhorn_terminal_mst,
    _terminal_mst,
    _terminal_mst_upper_bound,
    bound_based_deletions,
    _sd_bound,
    _long_edge_for_vertex,
)


# ---------------------------------------------------------------------------
# Brute-force exact Steiner tree / forest (edge-subset enumeration, small only)
# ---------------------------------------------------------------------------

def _groups_connected(edges, groups):
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u, v in edges:
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[ru] = rv
    for g in groups:
        if len(g) <= 1:
            continue
        r0 = find(g[0])
        if any(find(t) != r0 for t in g[1:]):
            return False
    return True


def _optimal_cost(G, groups, weight="weight"):
    edges = [(u, v, d.get(weight, 1)) for u, v, d in G.edges(data=True)]
    m = len(edges)
    best = float("inf")
    for r in range(0, m + 1):
        for combo in combinations(range(m), r):
            cost = sum(edges[i][2] for i in combo)
            if cost >= best:
                continue
            es = [(edges[i][0], edges[i][1]) for i in combo]
            if _groups_connected(es, groups):
                best = cost
    return best


def _random_graph(n, p, seed, wmax=6):
    rng = random.Random(seed)
    G = nx.Graph()
    G.add_nodes_from(range(n))
    perm = list(range(n))
    rng.shuffle(perm)
    for i in range(1, n):
        G.add_edge(perm[i], perm[rng.randrange(i)], weight=rng.randint(1, wmax))
    for i in range(n):
        for j in range(i + 1, n):
            if not G.has_edge(i, j) and rng.random() < p:
                G.add_edge(i, j, weight=rng.randint(1, wmax))
    return G


def test_bnd_reuses_terminal_mst_with_custom_weight(monkeypatch):
    import steinerpy.graph_reducer as reducer

    G = nx.Graph()
    G.add_weighted_edges_from([(0, 1, 1), (1, 2, 1), (0, 2, 1),
                              (0, 9, 20), (2, 9, 20)], weight="cost")
    # The terminal-MST weights always use "weight", independently of the
    # original graph's requested cost attribute.
    nx.set_edge_attributes(G, 1000, "weight")
    terminals = OrderedSet([0, 1, 2])
    vor = _voronoi2(G, terminals, "cost")
    tmst = _terminal_mst(G, terminals, vor[0], vor[1], "cost")

    def unexpected_sph(*args):
        pytest.fail("valid terminal MST should avoid rebuilding an SPH tree")

    monkeypatch.setattr(reducer, "_sph_upper_bound", unexpected_sph)
    assert _terminal_mst_upper_bound(tmst, terminals) == 2
    nodes, edges = bound_based_deletions(G, terminals, "cost", vor, tmst)
    assert nodes == {9}
    assert not edges


@pytest.mark.parametrize("invalid", [
    "absent", "missing_terminal", "extra_terminal", "disconnected", "cycle",
    "self_loop", "directed", "multigraph", "missing_weight", "negative",
    "infinite", "nan",
])
def test_bnd_falls_back_when_terminal_mst_unusable(monkeypatch, invalid):
    import steinerpy.graph_reducer as reducer

    G = nx.complete_graph(3)
    nx.set_edge_attributes(G, 1, "weight")
    terminals = OrderedSet(G)
    vor = _voronoi2(G, terminals, "weight")
    tmst = _terminal_mst(G, terminals, vor[0], vor[1], "weight")
    if invalid == "absent":
        tmst = None
    elif invalid == "missing_terminal":
        tmst.remove_node(2)
    elif invalid == "extra_terminal":
        tmst.add_edge(2, 3, weight=1)
    elif invalid == "disconnected":
        tmst.remove_edge(*next(iter(tmst.edges())))
    elif invalid == "cycle":
        tmst = G.copy()
    elif invalid == "self_loop":
        tmst.add_edge(0, 0, weight=0)
    elif invalid == "directed":
        tmst = nx.DiGraph(tmst)
    elif invalid == "multigraph":
        tmst = nx.MultiGraph(tmst)
    else:
        attr = next(iter(tmst.edges(data=True)))[2]
        if invalid == "missing_weight":
            attr.clear()
        else:
            attr["weight"] = {"negative": -1, "infinite": float("inf"),
                              "nan": float("nan")}[invalid]
    calls = []

    def sph(graph, terms, weight):
        calls.append((graph, terms, weight))
        return 2

    monkeypatch.setattr(reducer, "_sph_upper_bound", sph)
    assert bound_based_deletions(G, terminals, "weight", vor, tmst) == (set(), set())
    assert calls == [(G, terminals, "weight")]


@pytest.mark.parametrize("terminals", [[0, 1, 2], [0, 1, 2, 3]])
def test_bnd_terminal_mst_preserves_optimum_exhaustive(terminals):
    """Every four-node graph with edges absent, free, or of cost two."""
    terminals = OrderedSet(terminals)
    pairs = list(combinations(range(4), 2))
    for costs in product([None, 0, 2], repeat=len(pairs)):
        G = nx.Graph()
        G.add_nodes_from(range(4))
        for (u, v), cost in zip(pairs, costs):
            if cost is not None:
                G.add_edge(u, v, weight=cost)
        before = _optimal_cost(G, [list(terminals)])
        vor = _voronoi2(G, terminals, "weight")
        tmst = _terminal_mst(G, terminals, vor[0], vor[1], "weight")
        assert _terminal_mst_upper_bound(tmst, terminals) >= before
        nodes, edges = bound_based_deletions(G, terminals, "weight", vor, tmst)
        G.remove_nodes_from(nodes)
        G.remove_edges_from(edges)
        assert _optimal_cost(G, [list(terminals)]) == before


# ---------------------------------------------------------------------------
# Hand-built instances
# ---------------------------------------------------------------------------

def test_long_edge_deletes_cheaper_detour():
    """Triangle a-b-c: the long a-c edge (5) loses to the detour a-b-c (2)."""
    G = nx.Graph()
    G.add_edge("a", "b", weight=1)
    G.add_edge("b", "c", weight=1)
    G.add_edge("a", "c", weight=5)
    dels = long_edge_deletions(G, "weight")
    assert {tuple(sorted(e)) for e in dels} == {("a", "c")}


def test_long_edge_keeps_tight_edge():
    """No deletion when the detour is not strictly cheaper (equal cost)."""
    G = nx.Graph()
    G.add_edge("a", "b", weight=1)
    G.add_edge("b", "c", weight=1)
    G.add_edge("a", "c", weight=2)  # equals detour -> NOT deleted (strict test)
    assert long_edge_deletions(G, "weight") == set()


def test_special_distance_deletes_via_terminal_bottleneck():
    """A long chord across terminals is removed by the Special Distance test
    even though every single sub-edge is cheaper than the chord."""
    G = nx.Graph()
    # path of unit edges through terminals t0..t3
    terms = ["t0", "t1", "t2", "t3"]
    for i in range(3):
        G.add_edge(terms[i], terms[i + 1], weight=1)
    # a chord t0-t3 of cost 3: special distance (terminal bottleneck) is 1 < 3
    G.add_edge("t0", "t3", weight=3)
    dels = special_distance_deletions(G, OrderedSet(terms), "weight")
    assert {"t0", "t3"} in [set(e) for e in dels]


def test_special_distance_skipped_for_forest_via_heavy():
    """heavy_edge_deletions must NOT apply the terminal-hopping SD test across
    multiple groups (it would be unsound); long-edge still applies."""
    G = nx.Graph()
    G.add_edge("a", "b", weight=1)
    G.add_edge("b", "c", weight=1)
    G.add_edge("a", "c", weight=5)
    groups = [["a", "b"], ["c", "b"]]  # two groups -> forest
    dels = heavy_edge_deletions(G, groups, "weight",
                                special_distance=True, long_edge=True)
    # long-edge still removes the cheaper-detour chord; nothing unsound added
    assert {tuple(sorted(e)) for e in dels} == {("a", "c")}


# ---------------------------------------------------------------------------
# Fuzzed soundness: optimum preserved by the pure deletions
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("seed", range(40))
def test_deletions_preserve_tree_optimum(seed):
    G = _random_graph(random.Random(seed).randint(4, 7), 0.4, seed)
    if G.number_of_edges() > 14:
        pytest.skip("instance too large for brute force")
    nodes = list(G.nodes())
    rng = random.Random(seed + 100)
    groups = [rng.sample(nodes, rng.randint(2, min(4, len(nodes))))]
    before = _optimal_cost(G, groups)
    R = G.copy()
    changed = True
    while changed:
        changed = False
        for u, v in heavy_edge_deletions(R, groups, "weight",
                                         special_distance=True, long_edge=True):
            if R.has_edge(u, v):
                R.remove_edge(u, v)
                changed = True
    assert _optimal_cost(R, groups) == before


@pytest.mark.parametrize("seed", range(40))
def test_deletions_preserve_forest_optimum(seed):
    n = random.Random(seed).randint(5, 7)
    G = _random_graph(n, 0.45, seed * 3 + 1)
    if G.number_of_edges() > 14:
        pytest.skip("instance too large for brute force")
    nodes = list(G.nodes())
    rng = random.Random(seed + 7)
    sh = rng.sample(nodes, min(n, 6))
    h = max(2, len(sh) // 2)
    g1, g2 = sh[:h], sh[h:]
    if len(g2) < 2:
        pytest.skip("degenerate group")
    groups = [g1, g2]
    before = _optimal_cost(G, groups)
    R = G.copy()
    changed = True
    while changed:
        changed = False
        for u, v in heavy_edge_deletions(R, groups, "weight",
                                         special_distance=True, long_edge=True):
            if R.has_edge(u, v):
                R.remove_edge(u, v)
                changed = True
    assert _optimal_cost(R, groups) == before


@pytest.mark.parametrize("seed", range(30))
def test_preprocess_with_heavy_preserves_optimum_and_backmaps(seed):
    """Full preprocess_graph (degree + heavy + contraction) keeps the optimum
    value, and the solution back-maps to valid original-graph edges."""
    n = random.Random(seed).randint(4, 7)
    G = _random_graph(n, 0.4, seed * 5 + 2)
    if G.number_of_edges() > 13:
        pytest.skip("instance too large for brute force")
    nodes = list(G.nodes())
    rng = random.Random(seed + 11)
    single = rng.random() < 0.5
    if single:
        groups = [rng.sample(nodes, rng.randint(2, min(4, n)))]
    else:
        sh = rng.sample(nodes, min(n, 6))
        h = max(2, len(sh) // 2)
        groups = [sh[:h], sh[h:]]
        if len(groups[1]) < 2:
            pytest.skip("degenerate group")
    before = _optimal_cost(G, groups)
    R, tracker = preprocess_graph(G, groups, "weight",
                                  special_distance=True, long_edge=True)
    # value preserved on the reduced graph
    assert _optimal_cost(R, groups) == before
    # back-mapping yields existing, group-connecting edges of optimal weight
    # (find an optimal edge set on R, map it back)
    redges = [(u, v, d.get("weight", 1)) for u, v, d in R.edges(data=True)]
    m = len(redges)
    best, bestes = float("inf"), None
    for r in range(0, m + 1):
        for combo in combinations(range(m), r):
            cost = sum(redges[i][2] for i in combo)
            if cost >= best:
                continue
            es = [(redges[i][0], redges[i][1]) for i in combo]
            if _groups_connected(es, groups):
                best, bestes = cost, es
    mapped = map_solution_to_original(bestes, tracker, R)
    assert all(G.has_edge(u, v) for u, v in mapped)
    assert _groups_connected(mapped, groups)
    uniq = {tuple(sorted(e)) for e in mapped}
    assert sum(G[u][v]["weight"] for u, v in uniq) == before


# ---------------------------------------------------------------------------
# Accelerated internals: Voronoi diagram + Mehlhorn terminal MST
# ---------------------------------------------------------------------------

def test_voronoi_nearest_terminal_is_exact():
    """The single multi-source Dijkstra must agree with per-terminal distances."""
    G = _random_graph(12, 0.4, 77)
    terminals = {0, 5, 9}
    dist, base = _voronoi(G, terminals, "weight")
    for v in G.nodes():
        exact = min(
            nx.shortest_path_length(G, t, v, weight="weight") for t in terminals
        )
        assert dist[v] == pytest.approx(exact)
        # base must be a terminal that realises that distance
        assert nx.shortest_path_length(G, base[v], v, weight="weight") == pytest.approx(exact)


def test_mehlhorn_bottleneck_matches_complete_network():
    """Mehlhorn's Voronoi-boundary MST must give the same terminal bottleneck
    distances as the exact complete distance-network MST (minimax distances are
    invariant across spanning trees)."""
    G = _random_graph(14, 0.45, 31)
    terminals = {0, 3, 7, 11}
    dist, base = _voronoi(G, terminals, "weight")
    fast = _mehlhorn_terminal_mst(G, terminals, dist, base, "weight")

    # Reference: complete distance network on terminals, its MST, bottleneck.
    K = nx.Graph()
    for a in terminals:
        for b in terminals:
            if a < b:
                K.add_edge(a, b, weight=nx.shortest_path_length(G, a, b, weight="weight"))
    mst = nx.minimum_spanning_tree(K, weight="weight")
    for a in terminals:
        for b in terminals:
            if a == b:
                continue
            # bottleneck on the reference MST path
            path = nx.shortest_path(mst, a, b)
            ref = max(mst[u][v]["weight"] for u, v in zip(path, path[1:]))
            assert fast[a][b] == pytest.approx(ref)


def test_voronoi2_labels_are_exact_order_statistics():
    """The two-label multi-source Dijkstra must yield the smallest and second
    smallest per-terminal distances (the second over terminals distinct from
    the chosen nearest one — which equals the second order statistic regardless
    of tie-breaking)."""
    G = _random_graph(12, 0.4, 77)
    terminals = {0, 5, 9}
    d1, b1, d2, b2 = _voronoi2(G, terminals, "weight")
    for v in G.nodes():
        dists = sorted(
            (nx.shortest_path_length(G, t, v, weight="weight"), t) for t in terminals
        )
        assert d1[v] == pytest.approx(dists[0][0])
        assert nx.shortest_path_length(G, b1[v], v, weight="weight") == pytest.approx(d1[v])
        assert d2[v] == pytest.approx(dists[1][0])
        assert b2[v] != b1[v]
        assert nx.shortest_path_length(G, b2[v], v, weight="weight") == pytest.approx(d2[v])


def test_voronoi2_ties_follow_terminal_order_with_mixed_labels():
    graph = nx.Graph()
    graph.add_edges_from([("hub", 1), ("hub", "a"), ("hub", (2,))])
    d1, b1, d2, b2 = _voronoi2(graph, [(2,), "a", 1], "weight")
    assert d1["hub"] == d2["hub"] == 1
    assert (b1["hub"], b2["hub"]) == ((2,), "a")


def test_voronoi2_first_label_matches_voronoi():
    G = _random_graph(15, 0.35, 5)
    terminals = {1, 6, 11}
    dist, _base = _voronoi(G, terminals, "weight")
    d1, _b1, _d2, _b2 = _voronoi2(G, terminals, "weight")
    assert d1 == dist


def test_second_nearest_terminal_certifies_extra_sd_deletion():
    """An edge only the two-label SD bound can delete: the endpoints' nearest
    terminals are separated by a large bottleneck, but the second-nearest
    terminal of one endpoint is cheaply connected."""
    G = nx.Graph()
    G.add_edge("u", "ta", weight=1)
    G.add_edge("v", "tb", weight=1)
    G.add_edge("u", "tc", weight=2)
    G.add_edge("tc", "tb", weight=1)
    G.add_edge("u", "v", weight=2.5)
    terminals = OrderedSet(["ta", "tb", "tc"])

    vor = _voronoi2(G, terminals, "weight")
    bott = _mehlhorn_terminal_mst(G, terminals, vor[0], vor[1], "weight")
    # Nearest-only bound (classic test): max(1, b_T(ta, tb) = 3, 1) = 3 — keeps.
    nearest_only = (vor[0], vor[1], {}, {})
    assert _sd_bound("u", "v", nearest_only, bott) == pytest.approx(3)
    # Two-label bound routes u -> tc -> tb -> v: max(2, 1, 1) = 2 — deletes.
    assert _sd_bound("u", "v", vor, bott) == pytest.approx(2)

    dels = {tuple(sorted(e)) for e in special_distance_deletions(G, terminals, "weight")}
    assert ("u", "v") in dels
    # ...and the long-edge test alone would NOT delete it (detour costs 4).
    assert ("u", "v") not in {tuple(sorted(e)) for e in long_edge_deletions(G, "weight")}


@pytest.mark.parametrize("seed", range(25))
def test_accelerated_long_edge_matches_definition(seed):
    """Per-vertex long-edge deletion must equal the definition: delete {v,w} iff
    the shortest v-w distance is strictly below c({v,w})."""
    G = _random_graph(random.Random(seed).randint(5, 9), 0.4, seed * 2 + 1)
    got = {tuple(sorted(e)) for e in long_edge_deletions(G, "weight")}
    expected = set()
    for u, v, d in G.edges(data=True):
        if nx.shortest_path_length(G, u, v, weight="weight") < d["weight"] - 1e-9:
            expected.add(tuple(sorted((u, v))))
    assert got == expected


@pytest.mark.parametrize("cap,count", [(0, 0), (1, 0), (2, 1), (3, 2), (4, 3)])
def test_long_edge_keeps_finite_settlement_cap(monkeypatch, cap, count):
    from steinerpy import _parallel

    source, a, b, c, d = "source", 1, ("b",), frozenset({"c"}), "d"
    graph = nx.Graph()
    graph.add_weighted_edges_from([
        (source, a, 1), (source, b, 4), (source, c, 6), (source, d, 8),
        (a, b, 1), (b, c, 1), (c, d, 1),
    ])
    adj = {v: tuple((w, data["weight"]) for w, data in graph[v].items())
           for v in graph}
    monkeypatch.setattr(_parallel, "get_shared", lambda: (adj, cap, 1e-9))
    assert _long_edge_for_vertex(source) == [(source, v) for v in (b, c, d)][:count]


def test_long_edge_exhaustive_zero_cost_and_tied_graphs(monkeypatch):
    """Independent shortest-path oracle on every four-node 0/1/absent graph."""
    from steinerpy import _parallel

    nodes = ["source", 1, ("node",), frozenset({"node"})]
    pairs = list(combinations(nodes, 2))
    for costs in product((None, 0, 1), repeat=len(pairs)):
        graph = nx.Graph()
        graph.add_nodes_from(nodes)
        graph.add_weighted_edges_from(
            (u, v, cost) for (u, v), cost in zip(pairs, costs) if cost is not None)
        adj = {v: tuple((w, data["weight"]) for w, data in graph[v].items())
               for v in graph}
        monkeypatch.setattr(_parallel, "get_shared", lambda: (adj, len(nodes), 1e-9))
        for source in nodes:
            distances = nx.single_source_dijkstra_path_length(graph, source)
            expected = [(source, v) for v, cost in adj[source]
                        if distances[v] < cost - 1e-9]
            assert list(_long_edge_for_vertex(source)) == expected


def test_long_edge_strict_tolerance_and_self_loops(monkeypatch):
    from steinerpy import _parallel

    adj = {
        "s": (("s", 2), (0, 0), ("within", 1 + 0.5e-9), ("outside", 1 + 2e-9)),
        0: (("s", 0), ("within", 1), ("outside", 1)),
        "within": (("s", 1 + 0.5e-9), (0, 1)),
        "outside": (("s", 1 + 2e-9), (0, 1)),
    }
    monkeypatch.setattr(_parallel, "get_shared", lambda: (adj, 4, 1e-9))
    assert _long_edge_for_vertex("s") == [("s", "s"), ("s", "outside")]


def _original_bounded_long_edge(adj, source, max_settle, eps):
    """Frozen pre-optimization search: oracle for finite-cap output parity."""
    import heapq

    neighbors = adj.get(source, ())
    if not neighbors:
        return []
    maximum = max(cost for _, cost in neighbors)
    distances = {source: 0.0}
    sequence = 0
    queue = [(0.0, sequence, source)]
    settled = 0
    while queue and settled < max_settle:
        distance, _, node = heapq.heappop(queue)
        if distance > distances.get(node, float("inf")):
            continue
        if distance >= maximum:
            break
        settled += 1
        for neighbor, cost in adj.get(node, ()):
            candidate = distance + cost
            if candidate < distances.get(neighbor, float("inf")):
                distances[neighbor] = candidate
                sequence += 1
                heapq.heappush(queue, (candidate, sequence, neighbor))
    return [(source, neighbor) for neighbor, cost in neighbors
            if distances.get(neighbor, float("inf")) < cost - eps]


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("cap", [0, 1, 2, 3, 7, 30])
def test_long_edge_matches_original_bounded_search(monkeypatch, seed, cap):
    from steinerpy import _parallel

    rng = random.Random(seed)
    graph = nx.gnp_random_graph(12, 0.4, seed=seed)
    graph = nx.relabel_nodes(graph, {0: "source", 1: ("node",), 2: frozenset({2})})
    for _, _, data in graph.edges(data=True):
        data["weight"] = rng.choice([0, 1e-10, 0.5, 1, 1 + 2e-9, 3, 10])
    adj = {v: tuple((w, data["weight"]) for w, data in graph[v].items())
           for v in graph}
    monkeypatch.setattr(_parallel, "get_shared", lambda: (adj, cap, 1e-9))
    for source in graph:
        assert list(_long_edge_for_vertex(source)) == _original_bounded_long_edge(
            adj, source, cap, 1e-9)
