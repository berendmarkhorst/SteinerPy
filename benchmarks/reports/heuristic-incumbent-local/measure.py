"""Fresh-process path stress test: python measure.py CHECKOUT N SECONDS."""
import json
import resource
import sys
from time import perf_counter
sys.path.insert(0, sys.argv[1])
import networkx as nx
from steinerpy import SteinerProblem
n = int(sys.argv[2])
graph = nx.path_graph(n)
nx.set_edge_attributes(graph, 1, 'weight')
problem = SteinerProblem(graph, [[0, n - 1]], preprocess=False)
started = perf_counter()
solution = problem.get_solution(exact=False, time_limit=float(sys.argv[3]))
seconds = perf_counter() - started
assert solution.objective == n - 1
assert nx.is_connected(graph.edge_subgraph(solution.original_selected_edges))
assert solution.gap >= 0
print(json.dumps(dict(n=n, budget=float(sys.argv[3]), seconds=seconds,
    peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2,
    objective=solution.objective, gap=solution.gap)))
