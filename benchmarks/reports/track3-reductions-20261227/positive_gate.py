"""Explain the difference between ungated algebraic screening and the BND rule."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--checkout', type=Path, required=True)
p.add_argument('--input', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
sys.path.insert(0, str(a.checkout.resolve()))
import networkx as nx
from benchmarks.stp_parser import read_stp
from steinerpy import SteinerProblem
import steinerpy.graph_reducer as r

sha = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
original, groups = read_stp(a.input)
problem = SteinerProblem(original, groups, preprocess=True, dual_ascent=False)
graph = problem.graph
terminals = r.OrderedSet(problem.terminal_groups[0])
vor = r._voronoi2(graph, terminals, 'weight')
d1, b1, d2, _ = vor
regions = nx.Graph()
regions.add_nodes_from(terminals)
for u, v, data in graph.edges(data=True):
    t, s = b1[u], b1[v]
    if t == s:
        continue
    cost = data.get('weight', 1) + min(d1[u], d1[v])
    if not regions.has_edge(t, s) or cost < regions[t][s]['weight']:
        regions.add_edge(t, s, weight=cost)
costs = [data['weight'] for _, _, data in nx.minimum_spanning_tree(regions).edges(data=True)]
ungated = sum(costs) - max(costs)
guarded = r._voronoi_mst_bound(graph, terminals, d1, b1, 'weight')
zero_edges = [(u, v) for u, v, data in graph.edges(data=True) if data.get('weight', 1) <= 0]
radius = sorted(r._voronoi_radii(graph, d1, b1, 'weight').get(t, float('inf')) for t in terminals)
old_bound = sum(radius[:-2])
upper = r._sph_upper_bound(graph, terminals, 'weight')
assert len(zero_edges) == 1 and frozenset(zero_edges[0]) == frozenset((1459, 2184))
assert guarded == 0 and ungated == 3198856
result = dict(
    scope='Correctness/interpretation diagnostic, not a performance or solve result',
    source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=a.checkout, text=True).strip(),
    reducer_sha256=sha(r.__file__), input_sha256=sha(a.input), driver_sha256=sha(__file__),
    original_nonpositive_edges=[(u, v) for u, v, data in original.edges(data=True) if data.get('weight', 1) <= 0],
    reduced_nodes=len(graph), reduced_edges=graph.number_of_edges(), reduced_terminals=len(terminals),
    nonpositive_edges=zero_edges, region_connected=nx.is_connected(regions),
    ungated_region_bound=ungated, implemented_region_bound=guarded,
    radius_bound=old_bound, feasible_upper_bound=upper,
    ungated_algebraic_candidates=sum(d1[v] + d2[v] + max(old_bound, ungated) > upper + 1e-9 for v in graph if v not in terminals),
    guarded_candidates=sum(d1[v] + d2[v] + max(old_bound, guarded) > upper + 1e-9 for v in graph if v not in terminals),
)
a.output.write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2))
