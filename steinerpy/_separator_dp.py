"""Exact vertex elimination for small separators in sparse Steiner trees.

Each eliminated region exports a table of how its forest connects vertices
on the boundary. Components are disjoint bit masks. A singleton terminal is
implicit, since it must be connected even if no processed edge touches it.
"""

from heapq import heappop, heappush
from math import isfinite
from time import monotonic

import networkx as nx


_MAX_WIDTH = 9
_MAX_PAIRS = 2_000_000
_MIN_RANK_STATES = 40


def _order(graph, terminals, *, work_limit=None):
    """Greedily minimize fill edges, keeping one terminal until the end."""
    nodes = list(graph)
    index = {v: i for i, v in enumerate(nodes)}
    root = index[terminals[0]]
    required = {index[t] for t in terminals}
    adj = [{index[w] for w in graph[v]} for v in nodes]
    queue = []
    scores = {}

    def schedule(i):
        bag = adj[i]
        if i == root or len(bag) > _MAX_WIDTH:
            scores.pop(i, None)
            return
        # Double-counting missing pairs is enough to order the candidates.
        score = (sum(len(bag - adj[j]) - 1 for j in bag), len(bag),
                 -len(bag & required))
        if scores.get(i) != score:
            scores[i] = score
            heappush(queue, (score, i))

    for i in range(len(nodes)):
        schedule(i)
    order = []
    while queue:
        score, i = heappop(queue)
        if scores.get(i) != score:
            continue
        del scores[i]
        bag = adj[i]
        if work_limit is not None:
            # Scheduling estimate only. A rank-reduced table has at most
            # 3**width rows, summing over subsets of active vertices.
            work_limit -= 3 ** len(bag)
            if work_limit < 0:
                return None
        for j in bag:
            adj[j].remove(i)
            adj[j].update(bag)
            adj[j].remove(j)
        for j in bag:
            schedule(j)
        order.append(nodes[i])
    if len(order) == len(nodes) - 1:
        return order + [nodes[root]]


def _integer_total(graph, terminals, weight):
    """Return the cost sum for graphs eligible for separator DP."""
    if (len(graph) > 2048 or graph.number_of_edges() > 4096
            or graph.is_multigraph() or graph.is_directed()
            or len(set(terminals)) < 2 or not set(terminals) <= graph.nodes
            or nx.number_of_selfloops(graph) or not nx.is_connected(graph)):
        return None
    total = 0
    for _, _, data in graph.edges(data=True):
        cost = data.get(weight, 1)
        if not isfinite(cost) or cost < 0 or int(cost) != cost:
            return None
        total += int(cost)
    return total


def small_separator_work(graph, terminals, weight):
    """Whether a further reduction round is likely to cost more than DP."""
    from .dreyfus_wagner import dw_max_terminals

    return (dw_max_terminals() > 0 and _integer_total(graph, terminals, weight) is not None
            and _order(graph, list(terminals), work_limit=100_000) is not None)


def _join(left, right):
    """Unite two forests on the boundary, rejecting cycles."""
    if not right:
        return left
    if not left:
        return right
    parts = list(left)
    for block in right:
        separate = []
        for other in parts:
            overlap = block & other
            if not overlap:
                separate.append(other)
            elif overlap & (overlap - 1):
                return None
            else:
                block |= other
        separate.append(block)
        parts = separate
    return tuple(sorted(parts))


def _reduce(table, boundary, terminals):
    """Keep a minimum-weight basis of partition rows over GF(2).

    Each row marks the two-colourings constant on every component. For a
    fixed set of used vertices, restrict to columns with unused bits and
    one used bit fixed. Two rows then have an odd number of common columns
    iff their union connects that set (2**(components - 1) choices).
    Thus every completion of a discarded row also completes a no-costlier
    basis row. Keeping all columns merely repeats these patterns.
    """
    if len(table) < _MIN_RANK_STATES:
        return table
    ones = (1 << (1 << len(boundary))) - 1
    # Alternating runs of 1, 2, 4, ... bits for each boundary vertex.
    colour = {1 << i: ones // ((1 << (1 << j)) + 1)
              for j, i in enumerate(boundary)}
    required = terminals & sum(colour)
    bases = {}
    kept = {}
    for state in sorted(table, key=table.get):
        row = ones
        used = required
        for block in state:
            used |= block
            first = colour[block & -block]
            block &= block - 1
            while block:
                row &= ~(first ^ colour[block & -block])
                block &= block - 1
        basis = bases.setdefault(used, {})
        while row:
            pivot = row.bit_length()
            if pivot not in basis:
                basis[pivot] = row
                kept[state] = table[state]
                break
            row ^= basis[pivot]
    return kept


def _prune(graph, terminals, weight, deadline):
    """Try to expose narrow separators by deleting dual-certified edges."""
    from . import dual_ascent as da

    edges = list(graph.edges)
    arcs = edges + [(v, u) for u, v in edges]
    costs = da._arc_costs(graph, arcs, weight)
    bounds = []
    upper = float("inf")
    for root in sorted(terminals, key=graph.degree, reverse=True)[:2]:
        if monotonic() >= deadline:
            return None
        dual = da._ascent(arcs, root, terminals, costs, cut_limit=0, merge_terminals=True)
        bounds.append(dual)
        tree, ok = da._primal_for_group(
            graph, arcs, root, terminals, dual.reduced_costs, weight, False
        )
        if ok:
            tree = da.refine_primal_mst(graph, tree, terminals, weight)
            upper = min(upper, da._edges_cost(graph, tree, weight))
    if not isfinite(upper):
        return None
    reduced = graph.copy()
    for i, dual in enumerate(sorted(bounds, key=lambda d: d.lower_bound, reverse=True)):
        if monotonic() >= deadline:
            return None
        _, start, end = da._potentials_single(arcs, dual.reduced_costs, dual.root, terminals)
        if i == 0 and upper > dual.lower_bound:
            # A tree on zero-reduced-cost paths is only a primal candidate.
            # Price it on the full graph before testing any deletion.
            candidate = _saturated_tree(graph, terminals, weight, dual, start, end, deadline)
            if candidate is not None:
                upper = min(upper, da._edges_cost(graph, candidate, weight))
        fixed = da._fixable_arcs(arcs, dual.reduced_costs, start, end, dual.lower_bound, upper)
        # Both orientations must fail for the SAME root.
        reduced.remove_edges_from((u, v) for u, v in edges
                                  if (u, v) in fixed and (v, u) in fixed)
    component = nx.node_connected_component(reduced, terminals[0])
    if set(terminals) <= component:
        # A subgraph view may iterate a set and change the elimination order.
        reduced.remove_nodes_from(set(reduced) - component)
        return reduced


def _saturated_tree(graph, terminals, weight, dual, start, end, deadline):
    """Optimize over edges on zero-reduced-cost walks from root to terminals."""
    costs = dual.reduced_costs
    subgraph = nx.Graph()
    for u, v, data in graph.edges(data=True):
        if ((start[u] == costs[u, v] == end[v] == 0)
                or (start[v] == costs[v, u] == end[u] == 0)):
            subgraph.add_edge(u, v)
            subgraph[u][v][weight] = data.get(weight, 1)
    if (subgraph.size() == graph.size() or not set(terminals) <= subgraph.nodes
            or not nx.is_connected(subgraph)):
        return None
    order = _order(subgraph, terminals)
    if order:
        return _eliminate(subgraph, terminals, weight, deadline, order, min(100_000, _MAX_PAIRS))


def primal_candidate(graph, terminals, weight, ascent, deadline):
    """Return (tree, proven) within a small fraction of the full DP budget."""
    from .dual_ascent import _potentials_single
    from .dreyfus_wagner import dw_max_terminals

    if monotonic() >= deadline or dw_max_terminals() == 0:
        return None, False
    total = _integer_total(graph, terminals, weight)
    if total is None or total >= 2**53:
        return None, False
    # A narrow core can be cheaper to solve than reconstructing the
    # metric closure on thousands of original terminals.
    order = _order(graph, terminals, work_limit=30_000)
    if order:
        tree = _eliminate(graph, terminals, weight, deadline, order, min(100_000, _MAX_PAIRS))
        return tree, tree is not None
    dual = ascent.groups[0]
    _, start, end = _potentials_single(ascent.arcs, dual.reduced_costs, dual.root, terminals)
    return _saturated_tree(graph, terminals, weight, dual, start, end, deadline), False


def separator_tree(graph, terminals, weight, deadline):
    """Return exact reduced-graph edges or None to leave the graph to the MIP.

    Each table entry minimizes (integer cost, edge mask). The second key is
    additive on disjoint edge sets and makes every edge strictly costly,
    even at zero weight. A replacement completing a global minimum cannot
    create a cycle, since dropping a cycle edge would improve that minimum.
    """
    if monotonic() >= deadline:
        return None
    total = _integer_total(graph, terminals, weight)
    if total is None:
        return None
    order = _order(graph, terminals)
    # Reduced-cost fixing uses doubles. Keep every possible path sum exact.
    if not order and 8 * len(terminals) <= len(graph) and total < 2**53:
        graph = _prune(graph, terminals, weight, deadline)
        if graph is not None:
            order = _order(graph, terminals)
    if not order:
        return None
    return _eliminate(graph, terminals, weight, deadline, order, _MAX_PAIRS)


def _eliminate(graph, terminals, weight, deadline, order, remaining):
    """Combine forests in elimination order, within the given pair budget."""
    index = {v: i for i, v in enumerate(order)}
    required = sum(1 << index[t] for t in set(terminals))
    buckets = [[] for _ in order]
    edges = list(graph.edges)
    for k, (u, v) in enumerate(edges):
        cost = graph[u][v].get(weight, 1)
        i, j = sorted((index[u], index[v]))
        edge = (1 << i) | (1 << j)
        buckets[i].append(({i, j}, {(): (0, 0), (edge,): (int(cost), 1 << k)}))

    for i in range(len(order) - 1):
        if monotonic() >= deadline:
            return None
        children = buckets[i]
        boundary = set().union(*(bag for bag, _ in children)) - {i}
        children.sort(key=lambda child: len(child[1]), reverse=True)
        table = children[0][1]
        for _, child in children[1:]:
            remaining -= len(table) * len(child)
            if remaining < 0:
                return None
            merged = {}
            for left, (cost, chosen) in table.items():
                if len(merged) > 32768 or monotonic() >= deadline:
                    return None
                for right, (extra, added) in child.items():
                    state = _join(left, right)
                    if state is None:
                        continue
                    value = cost + extra, chosen | added
                    if state not in merged or value < merged[state]:
                        merged[state] = value
            table = merged
        children.clear()

        # Forget i. No component may lose its last contact with the root
        # side, and every forgotten terminal must have been connected.
        bit = 1 << i
        result = {}
        for state, value in table.items():
            if bit in state or (required & bit and not any(b & bit for b in state)):
                continue
            parts = []
            for block in state:
                block &= ~bit
                if block & (block - 1) or not block & required:
                    parts.append(block)
            key = tuple(parts)
            if key not in result or value < result[key]:
                result[key] = value
        if not result:
            return None
        buckets[min(boundary)].append((boundary, _reduce(result, boundary, required)))

    # All remaining regions meet at the implicit singleton root.
    chosen = 0
    for _, table in buckets[-1]:
        chosen |= table[()][1]
    return [edge for k, edge in enumerate(edges) if chosen & (1 << k)]
