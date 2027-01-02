(solver-backends)=
# Solving and interpreting results

Call `get_solution()` on a configured {class}`~steinerpy.Problem`.
HiGHS is installed with SteinerPy. Gurobi needs its Python package and a license;
see {doc}`../setup/installation`.

| `solver` | Backend | Availability |
|---|---|---|
| `"highs"` | HiGHS | Default; no additional installation. |
| `"gurobi"` | Gurobi | Optional package and license. |

```python
import networkx as nx
from steinerpy import Problem

graph = nx.Graph()
graph.add_weighted_edges_from([("A", "B", 1), ("B", "C", 2), ("A", "C", 5)])
problem = Problem(graph, terminals=["A", "C"])
solution = problem.get_solution(solver="highs", time_limit=60)
```

Both backends solve the supported model; they can return different selections
when solutions tie. `threads` controls solver threads and `log_file` selects a
solver log. A time limit can stop the solve before optimality is proved.

## Inspect the solution

```python
print(solution.edges)      # selected edges in the original graph
print(solution.objective)  # 3.0 in this example
print(solution.gap)        # 0.0: optimality proved
print(solution.runtime)    # reported solver runtime in seconds
```

`objective`, `edges`, `gap`, and `runtime` are the common result fields.
The objective depends on the model: cost for a plain tree, costs plus omitted
prizes for prize collection, signed weight for maximum-weight selection, or
coverage for a plain budget problem. Additional fields such as `selected_nodes`
and `connected_terminals` depend on the result type; see the
{ref}`solution-reference`.

Use `solution.edges` for the original graph, including edges restored after
preprocessing. Measure wall-clock time around construction and solving if you
need the total time for your application.

(input-and-certificate-guarantees)=
## Gaps and unsuccessful solves

`gap == 0.0` means optimality has been proved. A finite positive gap describes
the remaining certified bound difference; `math.inf` means no finite gap is
reported. The exact convention depends on the formulation, so do not interpret
every gap as a percentage error against a known optimum.

An interrupted solve may return a validated feasible solution with a positive
or unknown gap. If no valid incumbent exists, including an infeasible problem,
`get_solution()` raises `RuntimeError`. A time limit alone is never proof of
optimality. Invalid costs or unsupported model combinations can fail earlier,
when constructing the problem.

(warm-starts)=
## Reuse a feasible network

Pass `warm_start=` to `get_solution()` to give the exact solver a network it
can improve. For example, suppose a route becomes more expensive after the
first solve.

```python
import networkx as nx
from steinerpy import Problem

roads = nx.DiGraph()
roads.add_weighted_edges_from([("r", "a", 1), ("a", "t", 2), ("r", "t", 5)])
first = Problem(roads, root="r", terminals=["t"]).get_solution(
    warm_start=[("r", "t")]
)
assert first.objective == 3

roads["a"]["t"]["weight"] = 8
updated = Problem(roads, root="r", terminals=["t"])
fallback = updated.get_solution(warm_start=first, time_limit=0)
assert fallback.objective == 9
improved = updated.get_solution(warm_start=first, time_limit=60)
assert improved.objective == 5
```

Use original edge pairs, a previous solution, or a NetworkX subgraph.
For directed problems, arcs must point away from the root along paths to
the terminals. Use a subgraph or a solution with `selected_nodes` to identify
a selected vertex with no edges, such as a single shared group representative.

SteinerPy checks feasibility and recalculates the objective using the current
problem. If time runs out, the checked start remains available even when the
MIP solver found no feasible network. Check `gap` to see whether optimality was
proved. The next call starts fresh unless you supply another start.

A start can increase runtime, particularly when solving on the original graph
requires a larger model. See {ref}`warm-start-compatibility` for restrictions
and solver behavior.

For `PrizeCollectingProblem` and `MaxWeightConnectedSubgraph`, both backends
support the default penalty objective. Use
`problem.get_solution(solver="gurobi", warm_start=previous)` to reuse a
solution with Gurobi. The `pc_transform` option controls the
{ref}`objective convention <objective-conventions>` independently of the solver.

## Stop after a feasible solution

Pass `exact=False` when a feasible result is more useful than waiting for an
optimality proof:

```python
problem = Problem(
    nx.path_graph(6), terminals=[0],
    node_weights={n: 1 for n in range(6)},
    node_costs={n: 1 for n in range(6)}, node_budget=3,
)
solution = problem.get_solution(exact=False, time_limit=10)
assert len(solution.selected_nodes) <= 3
```

Plain Steiner trees/forests, eligible directed trees, rectilinear problems, and
classic PCST/MWCS retain their existing dual-ascent graph heuristics. Other
variants use their existing constrained model, stopping MIP search after the
first feasible incumbent. This includes groups, node costs, degree/hop limits,
edge/node budgets, penalties, and composed features. Both HiGHS and Gurobi
support first-feasible solves for these models.

Connectivity cuts and original-space validation still apply: an incumbent from
an incomplete cut model is not returned until connectivity is checked. Coverage
problems skip the second cost-minimization phase. Partial/full-terminal models
enforce leaf constraints directly because their legacy Big-M preference alone
does not guarantee leaves in an early incumbent.

`exact=False` may return a lower-quality solution, sometimes only mandatory
roots, and is not guaranteed to be faster. `time_limit` still applies to the
solver. A missing feasible incumbent raises `RuntimeError`; it is not a proof of
infeasibility. Only a genuine proof permits `gap == 0`; otherwise the gap may be
unknown (`math.inf`). A later call with `exact=True` starts a fresh exact solve.

The solver limits are HiGHS's
[`mip_max_improving_sols`](https://ergo-code.github.io/HiGHS/dev/options/definitions/#mip_max_improving_sols)
and Gurobi's
[`SolutionLimit`](https://docs.gurobi.com/projects/optimizer/en/current/reference/parameters.html#solutionlimit).

## Enumerating multiple optimal solutions

Use `get_optimal_solutions()` when you need distinct selections with the same
optimal objective. This example has two equally short paths:

```python
graph = nx.Graph()
graph.add_weighted_edges_from([
    ("A", "B", 1), ("B", "D", 1), ("A", "C", 1), ("C", "D", 1),
])
problem = Problem(graph, terminals=["A", "D"], preprocess=False)
pool = problem.get_optimal_solutions(limit=10, time_limit=30)
print(len(pool), pool.exhausted)  # 2 True
```

`pool.exhausted` is true only when no further optimum exists. A limit or an
interrupted proof can leave it false. `time_limit` applies to each solve in the
enumeration loop, not the entire pool.

Classic preprocessing can remove tied alternatives, which is why this example
disables it. Composed features and legacy transformed variants have different
enumeration restrictions. See the
[compatibility reference](../reference/compatibility.md#enumerating-multiple-optimal-solutions)
for scope and enumeration-safe preprocessing, and {doc}`performance` for tuning
ordinary solves.

## Compare near-optimal designs

For a construction-cost objective, request a greedy collection of minimal
designs within a fraction of the proven optimum.

```python
import networkx as nx
from steinerpy import Problem

graph = nx.Graph()
graph.add_weighted_edges_from([("A", "D", 100), ("A", "B", 51), ("B", "D", 51)])
pool = Problem(graph, terminals=["A", "D"]).get_alternative_solutions(
    limit=5, relative_gap=0.05, min_edge_difference=3,
)
assert pool.optimal_objective == 100
assert [s.objective for s in pool] == [100, 102]
```

The baseline counts toward `limit`. Removing one edge and adding two counts
as three changes. Every pair of designs must meet the specified distance.
Zero optimum allows only zero-cost designs. `solution.relative_deviation`
measures the cost increase relative to the baseline. `solution.gap` reports
the certified difference using the usual solution gap convention.

`AlternativeSolutionPool` exposes `solutions`, `optimal_objective` and
`exhausted`. Without a proven baseline the pool is empty and its optimum is
`None`. Exhaustion means no further minimal design meets the bounds relative
to the accepted set. Greedy selection does not guarantee a maximum-size set
or cost ordering. Each solver call gets its own `time_limit`. Checking many
similar designs can be expensive because the solver enumerates minimal
selections before testing diversity.

Use this method with ordinary edge and node costs, including design constraints.
Reward, penalty and coverage objectives are unsupported. For a hard spending
limit use `edge_limits` on your cost attribute instead of `budget`.

## Detailed reference

<span id="example-the-diamond-graph-tie"></span>

- [Example: the diamond-graph tie](../reference/compatibility.md#example-the-diamond-graph-tie)

<span id="implementation-and-scope"></span>

- [Implementation and scope](../reference/compatibility.md#implementation-and-scope)
