"""PCSTP / MWCSP -> Steiner Arborescence (SAP) transformation for SteinerPy.

Both Rehfeldt & Koch papers solve the prize-collecting Steiner tree problem
(PCSTP) and the maximum-weight connected subgraph problem (MWCSP) by the same
recipe: *change the problem class* — transform the problem to a rooted Steiner
Arborescence Problem (SAP) and solve the directed-cut formulation with dual
ascent.  SteinerPy already has a dual-ascent + directed-cut solver for the SAP
(``steinerpy.dual_ascent`` and ``steinerpy.mathematical_model``), so the
adaptation is mostly a *transformation* that turns a prize-collecting problem
into that SAP, plus a back-mapping from the arborescence to the original.

This module implements

* :func:`transform_pcstp_to_sap` — the (classic, forgo-prize) PCSTP-to-SAP
  transformation of Rehfeldt & Koch, "On the exact solution of prize-collecting
  Steiner tree problems" (ZIB 20-11, 2020), Transformation 2, *with the
  cost-shifting on non-proper potential terminals*;
* :func:`transform_mwcsp_to_pcstp` — the MWCSP-to-PCSTP reduction of the same
  report, Section 2.2 (``c(e):=-w0``, ``p(v):=w(v)-w0``);
* :func:`map_sap_solution_to_pcstp` — the back-mapping (report eq. 26-29) that
  recovers the original edges, the prize-collected vertices, and the exact
  PCSTP objective from an arborescence.

**Classic PCSTP objective.** ``C(S) = sum_{e in S} c(e) + sum_{v not in S} p(v)``
with ``c >= 0`` and ``p >= 0`` (forgo the prize of any vertex left out of the
tree ``S``).  This is the objective both papers solve; it is *not* the same as
SteinerPy's penalty/Big-M ``PrizeCollectingProblem`` model unless that model is
used with ``penalty_cost == 0`` (see ``objects._pc_eligible``).
"""

from dataclasses import dataclass, field
from typing import Dict, Hashable, List, Optional, Set, Tuple

import networkx as nx

Arc = Tuple[Hashable, Hashable]

# Sentinel node labels for the transformed graph.  Tuples with a reserved string
# head are practically collision-free with original node labels and format
# cleanly into the solver's variable-name strings.
ROOT = ("__pc_root__",)
HUB = ("__pc_hub__",)          # v0' in the report: the shared "forgo" hub


def _root_label():
    return ROOT


def _hub_label():
    return HUB


def _term_label(t) -> Arc:
    """Auxiliary terminal t'_i for the (proper) potential terminal ``t``."""
    return ("__pc_term__", t)


def _validate_nonnegative_costs(graph, weight: str, transform: str) -> None:
    negative = [
        (u, v, data.get(weight, 1))
        for u, v, data in graph.edges(data=True)
        if data.get(weight, 1) < 0
    ]
    if negative:
        raise ValueError(
            f"{transform} requires non-negative edge/arc costs; found "
            f"{negative[:5]}{' ...' if len(negative) > 5 else ''}."
        )


# ---------------------------------------------------------------------------
# Transform context
# ---------------------------------------------------------------------------

@dataclass
class PCTransform:
    """Everything needed to solve a PCSTP via its SAP and map the result back."""
    sap_graph: nx.DiGraph
    root: Hashable
    terminals: List[Hashable]          # the auxiliary t'_i (SAP terminals minus root)
    weight: str
    node_prizes: Dict
    proper_terminals: Set
    aux_arc_kind: Dict[Arc, str]       # 'orig' | 'root' | 'gadget' | 'collect'
    offset: float                      # pcstp_obj = sap_obj - offset
    big_m: float
    # Directed PCSTP context: the original graph is a DiGraph and the back-map
    # must preserve arc orientation.  ``pcstp_root`` is the mandatory root of
    # the rooted variant (None for the unrooted variant).
    directed: bool = False
    pcstp_root: Optional[Hashable] = None
    # Constant added to recover an MWCSP weight from a PCSTP objective:
    # mwcsp_weight = mwcsp_const - pcstp_obj.  None for a native PCSTP.
    mwcsp_const: Optional[float] = None
    # Original graph kept for direct (offset-independent) objective recomputation.
    _orig_graph: Optional[nx.Graph] = field(default=None, repr=False)
    # Optional zero-cost quotient; expansion happens after choosing a PCST tree.
    zero_contraction: object = field(default=None, repr=False)


# ---------------------------------------------------------------------------
# Proper / non-proper potential terminals
# ---------------------------------------------------------------------------

def _min_incident_cost(graph, v, weight: str) -> float:
    costs = [data.get(weight, 1) for _, _, data in graph.edges(v, data=True)]
    return min(costs) if costs else float("inf")


def is_proper_potential_terminal(graph, v, node_prizes: Dict, weight: str = "weight") -> bool:
    """``t`` is a *proper* potential terminal iff ``p(t) > min`` incident edge cost.

    (Rehfeldt & Koch 2020, Sec. 2.)  A non-proper potential terminal (``0 <
    p(t) <= min`` incident cost) is handled by *cost-shifting* its incoming arcs
    rather than by a terminal gadget, which keeps every shifted arc cost ``>= 0``.
    """
    p = node_prizes.get(v, 0)
    if p <= 0:
        return False
    return p > _min_incident_cost(graph, v, weight)


# ---------------------------------------------------------------------------
# PCSTP -> SAP
# ---------------------------------------------------------------------------

def transform_pcstp_to_sap(
    graph: nx.Graph,
    node_prizes: Dict,
    weight: str = "weight",
    big_m: Optional[float] = None,
) -> PCTransform:
    """Classic forgo-prize PCSTP ``(graph, node_prizes)`` -> equivalent SAP.

    Builds the directed graph ``G' = (V', A')`` of Rehfeldt & Koch (2020),
    Transformation 2:

    * every original undirected edge ``{v, w}`` becomes the two arcs ``(v, w)``
      and ``(w, v)``; the head's prize is *cost-shifted* into the arc when the
      head is a **non-proper** potential terminal:
      ``c'(v, w) = c({v, w}) - p(w)`` if ``w`` non-proper, else ``c({v, w})``
      (this keeps all arc costs ``>= 0``);
    * an artificial root ``r'`` and a shared forgo-hub ``v0'`` are added; for
      each **proper** potential terminal ``t`` an auxiliary terminal ``t'`` is
      added together with arcs ``(r', t)=M``, ``(t, v0')=0``, ``(t, t')=0`` and
      ``(v0', t')=p(t)``;
    * the SAP terminals are ``{t'} U {r'}``.

    The big-M ``M`` anchors the tree to ``r'`` through exactly one arc; the
    objective is recovered exactly via ``pcstp_obj = sap_obj - offset`` with
    ``offset = M - sum p(non-proper potential terminals)``.

    :returns: a :class:`PCTransform`.
    """
    _validate_nonnegative_costs(graph, weight, "transform_pcstp_to_sap")
    proper: Set = set()
    nonproper: Set = set()
    for v in graph.nodes():
        if node_prizes.get(v, 0) > 0:
            if is_proper_potential_terminal(graph, v, node_prizes, weight):
                proper.add(v)
            else:
                nonproper.add(v)

    sum_proper = sum(node_prizes[t] for t in proper)
    sum_nonproper = sum(node_prizes[t] for t in nonproper)
    # M must strictly exceed any single forgo so the optimum uses exactly one
    # (r', t) anchor arc (never a second one in place of forgoing a terminal).
    if big_m is None:
        big_m = sum_proper + max((node_prizes[t] for t in proper), default=0.0) + 1.0

    D = nx.DiGraph()
    D.add_nodes_from(graph.nodes())
    aux_kind: Dict[Arc, str] = {}

    # Original edges -> two cost-shifted arcs.
    for u, v, data in graph.edges(data=True):
        c = data.get(weight, 1)
        for (a, b) in ((u, v), (v, u)):
            shifted = c - node_prizes[b] if b in nonproper else c
            # Guard against tiny negative round-off.
            D.add_edge(a, b, **{weight: max(0.0, shifted)})
            aux_kind[(a, b)] = "orig"

    # Gadgets for proper potential terminals.
    root, hub = _root_label(), _hub_label()
    D.add_node(root)
    terminals: List = []
    if proper:
        D.add_node(hub)
    for t in proper:
        tp = _term_label(t)
        D.add_node(tp)
        terminals.append(tp)
        D.add_edge(root, t, **{weight: big_m});       aux_kind[(root, t)] = "root"
        D.add_edge(t, hub, **{weight: 0.0});          aux_kind[(t, hub)] = "gadget"
        D.add_edge(t, tp, **{weight: 0.0});           aux_kind[(t, tp)] = "gadget"
        D.add_edge(hub, tp, **{weight: node_prizes[t]}); aux_kind[(hub, tp)] = "collect"

    offset = big_m - sum_nonproper

    return PCTransform(
        sap_graph=D, root=root, terminals=terminals, weight=weight,
        node_prizes=dict(node_prizes), proper_terminals=proper,
        aux_arc_kind=aux_kind, offset=offset, big_m=big_m,
        _orig_graph=graph,
    )


# ---------------------------------------------------------------------------
# Directed PCSTP -> SAP
# ---------------------------------------------------------------------------

def transform_directed_pcstp_to_sap(
    graph: nx.DiGraph,
    node_prizes: Dict,
    weight: str = "weight",
    root: Optional[Hashable] = None,
    big_m: Optional[float] = None,
) -> PCTransform:
    """Directed (prize-collecting Steiner arborescence) PCSTP -> equivalent SAP.

    Directed counterpart of :func:`transform_pcstp_to_sap` (Rehfeldt & Koch
    2020, Transformation 2, adapted to digraphs): the original arcs are kept
    with their own orientation and per-arc cost — no bidirecting of undirected
    edges — and the prize gadgets are attached on top.  For clarity no
    cost-shifting is performed; every potential terminal (``p(v) > 0``) gets a
    gadget.

    **Unrooted** (``root is None``): an artificial root ``r'`` is added with an
    anchor arc ``(r', v) = M`` to *every* original vertex — in a digraph the
    optimal arborescence may be rooted at a prize-less vertex (e.g. a source
    whose arcs lead to several prize nodes), so anchoring only at potential
    terminals would be unsound.  A shared forgo-hub ``v0'`` is reachable from
    every potential terminal via ``(t, v0') = 0``; each potential terminal
    ``t`` gets an auxiliary SAP terminal ``t'`` with ``(t, t') = 0`` and
    ``(v0', t') = p(t)``.  Exactly one anchor arc is used at the optimum
    (``M`` exceeds the total prize), and ``pcstp_obj = sap_obj - M``, so
    ``offset = M``.  Trees containing no potential terminal are not
    representable, but they are dominated by the empty tree, which the caller
    compares separately (:func:`best_trivial_pcstp`).

    **Rooted** (``root`` given): the SAP is rooted at the *real* ``root``
    vertex — no anchor arcs and no big-M are needed.  The forgo-hub is entered
    directly via ``(root, v0') = 0``, so every arborescence containing the
    root (including the root-only tree) is representable and
    ``pcstp_obj = sap_obj`` (``offset = 0``).

    :param graph: directed graph (``nx.DiGraph``) with non-negative arc costs.
    :param node_prizes: dict mapping node -> prize (``>= 0``).
    :param root: optional mandatory root of the arborescence.
    :param big_m: anchor-arc cost for the unrooted variant (auto-chosen when
        omitted); unused for the rooted variant.
    :returns: a :class:`PCTransform` with ``directed=True``.
    """
    if not isinstance(graph, nx.DiGraph):
        raise ValueError(
            "transform_directed_pcstp_to_sap requires a directed graph (nx.DiGraph)."
        )
    _validate_nonnegative_costs(
        graph, weight, "transform_directed_pcstp_to_sap"
    )
    if root is not None and root not in graph:
        raise ValueError(f"root {root!r} is not in the graph.")

    potential: Set = {v for v in graph.nodes() if node_prizes.get(v, 0) > 0}
    sum_p = sum(node_prizes[t] for t in potential)
    if big_m is None:
        big_m = sum_p + max((node_prizes[t] for t in potential), default=0.0) + 1.0

    D = nx.DiGraph()
    D.add_nodes_from(graph.nodes())
    aux_kind: Dict[Arc, str] = {}

    # Original arcs keep their own orientation and cost (no bidirecting).
    for u, v, data in graph.edges(data=True):
        D.add_edge(u, v, **{weight: data.get(weight, 1)})
        aux_kind[(u, v)] = "orig"

    hub = _hub_label()
    terminals: List = []
    if root is None:
        sap_root = _root_label()
        D.add_node(sap_root)
        # Any vertex may root the optimal arborescence: anchor them all.
        for v in graph.nodes():
            D.add_edge(sap_root, v, **{weight: big_m})
            aux_kind[(sap_root, v)] = "root"
        if potential:
            D.add_node(hub)
        for t in potential:
            tp = _term_label(t)
            D.add_node(tp)
            terminals.append(tp)
            D.add_edge(t, hub, **{weight: 0.0});          aux_kind[(t, hub)] = "gadget"
            D.add_edge(t, tp, **{weight: 0.0});           aux_kind[(t, tp)] = "gadget"
            D.add_edge(hub, tp, **{weight: node_prizes[t]}); aux_kind[(hub, tp)] = "collect"
        offset = big_m
    else:
        sap_root = root
        if potential:
            D.add_node(hub)
            # The mandatory root is always in the tree, so the forgo-hub is
            # entered directly from it (no anchor / big-M machinery needed).
            D.add_edge(root, hub, **{weight: 0.0})
            aux_kind[(root, hub)] = "gadget"
        for t in potential:
            tp = _term_label(t)
            D.add_node(tp)
            terminals.append(tp)
            D.add_edge(t, tp, **{weight: 0.0});           aux_kind[(t, tp)] = "gadget"
            D.add_edge(hub, tp, **{weight: node_prizes[t]}); aux_kind[(hub, tp)] = "collect"
        offset = 0.0
        big_m = 0.0

    return PCTransform(
        sap_graph=D, root=sap_root, terminals=terminals, weight=weight,
        node_prizes=dict(node_prizes), proper_terminals=potential,
        aux_arc_kind=aux_kind, offset=offset, big_m=big_m,
        directed=True, pcstp_root=root,
        _orig_graph=graph,
    )


# ---------------------------------------------------------------------------
# MWCSP -> PCSTP (then compose with transform_pcstp_to_sap)
# ---------------------------------------------------------------------------

def transform_mwcsp_to_pcstp(
    graph: nx.Graph,
    node_weights: Dict,
    weight: str = "weight",
) -> Tuple[nx.Graph, Dict, float]:
    """MWCSP ``(graph, node_weights)`` -> equivalent classic PCSTP.

    Rehfeldt & Koch (2020), Sec. 2.2: let
    ``w0 = min(0, min_v w(v))``. Define edge costs ``c(e) := -w0``
    (``> 0`` when some weight is negative) and prizes
    ``p(v) := w(v) - w0 >= 0``.  Maximising ``sum_{v in S} w(v)`` over connected
    ``S`` is then equivalent to minimising the PCSTP objective, and the original
    weight is recovered by ``mwcsp_weight = mwcsp_const - pcstp_obj`` with
    ``mwcsp_const = (1 - n) * w0 + sum_v w(v)``.

    :returns: ``(pcstp_graph, pcstp_prizes, mwcsp_const)``.  The returned graph
        reuses the original topology with uniform edge cost ``-w0``.
    """
    if not node_weights:
        raise ValueError("node_weights must be non-empty for MWCSP.")
    # Clamping at zero matters when all node weights are positive. The algebraic
    # tree transformation still works with a positive shift, but it would create
    # negative edge costs and invalidate the SAP shortest-path/cut machinery.
    w0 = min(0, min(node_weights.get(v, 0) for v in graph.nodes()))
    n = graph.number_of_nodes()

    pc_graph = nx.Graph()
    pc_graph.add_nodes_from(graph.nodes())
    edge_cost = -w0  # >= 0; zero when all node weights are non-negative
    for u, v in graph.edges():
        pc_graph.add_edge(u, v, **{weight: edge_cost})

    prizes = {v: node_weights.get(v, 0) - w0 for v in graph.nodes()}
    mwcsp_const = (1 - n) * w0 + sum(node_weights.get(v, 0) for v in graph.nodes())
    return pc_graph, prizes, mwcsp_const


# ---------------------------------------------------------------------------
# SAP arborescence -> PCSTP solution
# ---------------------------------------------------------------------------

def map_sap_solution_to_pcstp(
    ctx: PCTransform,
    sap_arcs: List[Arc],
) -> Tuple[List[Tuple], List, float]:
    """Map an arborescence (list of SAP arcs) back to a *valid* PCSTP tree.

    Strips every auxiliary arc (root / gadget / collect) to recover the original
    undirected edges used.  A classic PCSTP solution must be a **single connected
    tree**, but an SAP arborescence may legitimately branch from the artificial
    root ``r'`` to several potential terminals (each branch a separate subtree),
    which maps to a *forest*.  We therefore evaluate every connected component of
    the recovered original-edge subgraph (each isolated gadget-collected terminal
    is its own component, plus the empty tree) as a candidate single-tree PCSTP
    solution and return the cheapest:

        ``pcstp_obj(C) = sum_{e in C} c(e) + (sum_all p - sum_{v in C} p(v))``.

    For an exact (one-anchor) arborescence there is a single component, so this is
    a no-op; for a heuristic primal that branched, it extracts the best valid
    sub-tree.

    For a **directed** context (``ctx.directed``) the back-map preserves arc
    orientation instead of collapsing to undirected edges: the recovered
    original arcs form one directed arborescence per anchor.  In the rooted
    variant only the arcs reachable from ``ctx.pcstp_root`` are kept (the root
    is always part of the solution); in the unrooted variant every weakly
    connected component — a directed arborescence rooted at its anchor vertex —
    is evaluated and the cheapest is returned, exactly as in the undirected
    case.

    :returns: ``(original_edges, collected_nodes, pcstp_objective)``.
    """
    if ctx.directed:
        return _map_sap_solution_to_directed_pcstp(ctx, sap_arcs)

    arc_set = set(sap_arcs)
    kind = ctx.aux_arc_kind

    seen: Set[frozenset] = set()
    H = nx.Graph()
    for a in sap_arcs:
        if kind.get(a) == "orig":
            key = frozenset(a)
            if key not in seen:
                seen.add(key)
                w = ctx._orig_graph.get_edge_data(a[0], a[1]).get(ctx.weight, 1)
                H.add_edge(a[0], a[1], _w=w)
    # Proper terminals reached through their own (t, t') gadget arc: include even
    # if they have no original edge (isolated single-terminal tree).
    for t in ctx.proper_terminals:
        if (t, _term_label(t)) in arc_set:
            H.add_node(t)

    total_prize = sum(p for p in ctx.node_prizes.values() if p > 0)
    best_edges: List[Tuple] = []
    best_nodes: List = []
    best_obj = total_prize  # the empty tree (forgo everything)

    for comp in nx.connected_components(H):
        sub = H.subgraph(comp)
        edge_cost = sum(d.get("_w", 1) for _, _, d in sub.edges(data=True))
        comp_prize = sum(ctx.node_prizes.get(v, 0) for v in comp)
        obj = edge_cost + (total_prize - comp_prize)
        if obj < best_obj - 1e-12:
            best_obj = obj
            best_edges = [(u, v) for u, v in sub.edges()]
            best_nodes = sorted(comp, key=lambda n: str(n))

    return best_edges, best_nodes, best_obj


def _map_sap_solution_to_directed_pcstp(
    ctx: PCTransform,
    sap_arcs: List[Arc],
) -> Tuple[List[Arc], List, float]:
    """Orientation-preserving back-map for a directed PCSTP context.

    See :func:`map_sap_solution_to_pcstp`; recovered arcs keep the orientation
    they have in the original ``nx.DiGraph``.
    """
    arc_set = set(sap_arcs)
    kind = ctx.aux_arc_kind

    H = nx.DiGraph()
    for a in sap_arcs:
        if kind.get(a) == "orig":
            w = ctx._orig_graph.get_edge_data(a[0], a[1]).get(ctx.weight, 1)
            H.add_edge(a[0], a[1], _w=w)
    # Potential terminals collected through their own (t, t') gadget arc:
    # include even without an original arc (isolated single-vertex tree).
    for t in ctx.proper_terminals:
        if (t, _term_label(t)) in arc_set:
            H.add_node(t)

    total_prize = sum(p for p in ctx.node_prizes.values() if p > 0)

    if ctx.pcstp_root is not None:
        # Rooted variant: the solution is the arborescence grown from the
        # mandatory root; anything not reachable from it is a SAP artifact.
        r = ctx.pcstp_root
        H.add_node(r)
        reach = {r} | nx.descendants(H, r)
        arcs = [(u, v) for (u, v) in H.edges() if u in reach]
        edge_cost = sum(H[u][v]["_w"] for (u, v) in arcs)
        comp_prize = sum(ctx.node_prizes.get(v, 0) for v in reach)
        obj = edge_cost + (total_prize - comp_prize)
        return arcs, sorted(reach, key=lambda n: str(n)), obj

    # Unrooted variant: each weakly connected component is one anchored
    # directed arborescence (SAP in-degrees are <= 1, so anchored subtrees are
    # vertex-disjoint); evaluate each as a candidate and keep the cheapest,
    # against the empty-tree baseline.
    best_edges: List[Arc] = []
    best_nodes: List = []
    best_obj = total_prize  # the empty tree (forgo everything)
    for comp in nx.weakly_connected_components(H):
        sub = H.subgraph(comp)
        edge_cost = sum(d.get("_w", 1) for _, _, d in sub.edges(data=True))
        comp_prize = sum(ctx.node_prizes.get(v, 0) for v in comp)
        obj = edge_cost + (total_prize - comp_prize)
        if obj < best_obj - 1e-12:
            best_obj = obj
            best_edges = list(sub.edges())
            best_nodes = sorted(comp, key=lambda n: str(n))
    return best_edges, best_nodes, best_obj


def pcstp_steiner_candidate(graph, node_prizes: Dict,
                            weight: str = "weight") -> Optional[Tuple[List, List]]:
    """A "connect every prize node, then prune" PCSTP construction candidate.

    Builds a Steiner tree spanning *all* prize-bearing nodes (Mehlhorn 1988 via
    networkx) — strong on instances where most prizes are worth collecting (the
    P-type JMP set), exactly where the dual-ascent SAP primal is weakest. The
    caller feeds it to :func:`refine_pcstp_tree`, whose pruning then drops any
    prize whose connection cost exceeds its value. Returns ``(edges, nodes)`` or
    ``None`` when there are <2 prize nodes or the graph is disconnected.
    """
    terms = [v for v, p in node_prizes.items() if p > 0 and graph.has_node(v)]
    if len(terms) < 2:
        return None
    if any(d.get(weight, 1) < 0 for _, _, d in graph.edges(data=True)):
        return None  # Mehlhorn (shortest paths) needs nonnegative edge costs
    from networkx.algorithms.approximation import steiner_tree
    try:
        tree = steiner_tree(graph, terms, weight=weight, method="mehlhorn")
    except Exception:
        return None
    return list(tree.edges()), list(tree.nodes())


def _strong_prune_tree(tree, node_prizes: Dict, weight: str = "weight"):
    """Return the best connected subtree (or empty tree) of an undirected forest.

    Maximize collected prizes minus edge costs, including signed costs/prizes.
    Each connected subtree has one highest vertex in an arbitrary rooting;
    testing every vertex as that highest vertex avoids rerooting. The iterative
    dynamic program and reconstruction take O(n) time and space. This is only
    for unrooted PCSTP, without compulsory vertices or other side constraints.
    """
    parent, order = {}, []
    for root in tree:
        if root in parent:
            continue
        parent[root] = root
        stack = [root]
        while stack:
            v = stack.pop()
            order.append(v)
            for u in tree[v]:
                if u not in parent:
                    parent[u] = v
                    stack.append(u)

    payoff = {v: node_prizes.get(v, 0) for v in order}
    best, best_payoff = None, 0
    for v in reversed(order):
        if payoff[v] > best_payoff:
            best, best_payoff = v, payoff[v]
        u = parent[v]
        if u != v:
            payoff[u] += max(0, payoff[v] - tree[u][v].get(weight, 1))

    if best is None:
        return [], []
    edges, nodes, stack = [], [], [best]
    while stack:
        v = stack.pop()
        nodes.append(v)
        for u in tree[v]:
            if parent[u] == v and payoff[u] > tree[v][u].get(weight, 1):
                edges.append((v, u))
                stack.append(u)
    return edges, nodes


def _pruning_forest(graph, vertices, weight):
    """Build only the induced Kruskal adjacency needed by strong pruning."""
    from math import isnan
    from operator import itemgetter

    induced = graph.subgraph(vertices)
    if graph.is_multigraph() or graph.is_directed():
        return nx.minimum_spanning_tree(induced, weight=weight)

    # Keep induced node order and stable edge ties without copying attributes.
    tree = {}
    edges = []
    for u in induced:
        tree[u] = {}
        for v, data in graph[u].items():
            if v in vertices and v not in tree:
                cost = data.get(weight, 1)
                if isnan(cost):
                    raise ValueError(f"NaN found as an edge weight. Edge {(u, v, data)}")
                edges.append((cost, u, v, data))
    edges.sort(key=itemgetter(0))
    components = nx.utils.UnionFind()
    needed = len(tree) - 1
    for _, u, v, data in edges:
        if components[u] != components[v]:
            components.union(u, v)
            tree[u][v] = tree[v][u] = data
            needed -= 1
            if not needed:
                break
    return tree


def _insert_prizes(graph, selected, prizes, weight):
    """Reconstruct only profitable paths, stopping at previously added segments."""
    from .graph_reducer import _voronoi

    cutoff = max((p for v, p in prizes.items() if v not in selected), default=0)
    if cutoff <= 0:
        return
    parents = {}
    dist, _ = _voronoi(graph, selected, weight, cutoff=cutoff, parents=parents)
    for v, p in prizes.items():
        if v in selected or v not in dist or p <= dist[v] + 1e-12:
            continue
        path = []
        while v not in selected:
            path.append(v)
            v = parents[v]
        selected.update(reversed(path))


def refine_pcstp_tree(graph, edges, nodes, node_prizes: Dict,
                      weight: str = "weight") -> Tuple[List[Tuple], List, float]:
    """Local-search cleanup of a feasible PCSTP tree (forgo-prize objective).

    The dual-ascent SAP primal is often weak — it can both carry redundant edges
    *and* miss profitable prizes. Three cost-monotone moves, looped to a fixpoint
    on the objective ``sum_{e} c(e) + (sum_all p - sum_{v in tree} p(v))``:

    * **insertion** — connect any prize node ``v`` whose prize exceeds its
      shortest-path distance to the current tree (collecting it lowers the
      objective by ``p(v) - dist`` and is the move that *adds* missing prizes);
    * **MST** — recompute a minimum spanning tree over the spanned vertices so
      cheaper chords replace the path-union's redundant edges;
    * **strong pruning** — retain the most profitable connected subtree of the
      MST, dropping whole unprofitable branches even when their leaves pay for
      their own incident edges (the tree DP also used by ``pcst_fast``).

    Every move is non-increasing in the objective, so the result is never worse
    than the input tree. ``edges``/``nodes`` are the current tree (in ``graph``);
    returns the refined ``(edges, nodes, objective)``.
    """
    total = sum(p for p in node_prizes.values() if p > 0)

    def objective(es, ns):
        ec = sum(graph[u][v].get(weight, 1) for (u, v) in es)
        return ec + (total - sum(node_prizes.get(n, 0) for n in ns))

    verts = set(nodes) | {v for e in edges for v in e}
    if not verts and node_prizes:  # seed construction from the best single node
        seed = max(node_prizes, key=lambda v: node_prizes.get(v, 0))
        if node_prizes.get(seed, 0) > 0 and graph.has_node(seed):
            verts = {seed}
    if not verts:
        return [], [], total

    # Only the insertion move needs nonnegative edge costs.
    has_neg = any(d.get(weight, 1) < 0 for _, _, d in graph.edges(data=True))

    cur_edges = [e for e in edges if e[0] in verts and e[1] in verts]
    cur_obj = objective(cur_edges, verts)
    for _ in range(2 * graph.number_of_nodes() + 2):  # bounded fixpoint
        trial_verts = set(verts)
        # 1) greedy insertion of profitable prize nodes (nonnegative costs only)
        if not has_neg:
            _insert_prizes(graph, trial_verts, node_prizes, weight)
        # 2) MST over the spanned vertices (single node -> empty tree)
        tree = _pruning_forest(graph, trial_verts, weight)
        # 3) optimize over all connected subtrees, including singleton/empty
        new_edges, new_nodes = _strong_prune_tree(tree, node_prizes, weight)
        new_obj = objective(new_edges, new_nodes)
        if new_obj > cur_obj:
            break
        improved = new_obj < cur_obj - 1e-9
        cur_edges, verts, cur_obj = new_edges, set(new_nodes), new_obj
        if not improved or not verts:
            break
    return cur_edges, sorted(verts, key=str), objective(cur_edges, verts)


def best_trivial_pcstp(node_prizes: Dict) -> Tuple[List, float]:
    """Best single-vertex / empty PCSTP solution.

    The SAP can represent neither the empty tree nor a single non-proper /
    Steiner vertex, so the caller must compare its result with this baseline.
    Returns ``([best_node] or [], objective)`` where the single-vertex objective
    is ``sum_all p - max_v p(v)`` and the empty-tree objective is ``sum_all p``.
    """
    total = sum(p for p in node_prizes.values() if p > 0)
    if not node_prizes:
        return [], 0.0
    best_node = max(node_prizes, key=lambda v: node_prizes.get(v, 0))
    best_p = node_prizes.get(best_node, 0)
    if best_p <= 0:
        return [], total  # empty tree is best
    return [best_node], total - best_p
