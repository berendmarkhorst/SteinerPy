# Algorithm notes

This reference describes the classic solver paths and their experimental options.
For settings to try on a model, start with the [performance guide](../guide/performance.md).
General feature composition uses separate formulations; consult the
[compatibility reference](compatibility.md) before enabling classic accelerators.

## Dual-ascent accelerator

An optional [Wong (1984)](https://doi.org/10.1007/BF02612335) dual-ascent procedure can speed up the exact solve.
It computes, cheaply, a lower bound, a feasible primal solution, and *reduced costs*; following [Leitner et al. (2018)](https://doi.org/10.1007/s10589-017-9966-x) the reduced costs are used to fix variables to zero (eliminate arcs/edges that cannot appear in any optimal solution) before HiGHS/Gurobi runs.
When the bound matches the heuristic, the instance is solved without building the ILP at all.

On undirected single trees with at least 12 terminals, the first ascent
uses the model root. Up to three high-degree alternatives allow a later
terminal to take over a growing region once a saturated path connects the
two. This also supplies candidates and bounds to `exact=False`. The solver
retains the strongest lower bound and cheapest feasible tree separately.

```python
from steinerpy import Problem

# Enable per problem (constructor) ...
solution = Problem(graph, terminals=terminals, dual_ascent=True).get_solution()

# ... or per call (overrides the constructor flag)
solution = Problem(graph, terminals=terminals).get_solution(dual_ascent=True)
```

It is off by default and returns the same optimum as the baseline.
Supported for Steiner tree, forest (multi-root), and directed ({class}`~steinerpy.DirectedSteinerProblem`) problems; it is skipped automatically when a `budget` or `max_degree` modifier is set, and for the prize-collecting / node-weighted variants.

When enabled it additionally warm-starts the cut loop with the Steiner cuts found during dual ascent and runs a multi-start primal from several roots, so many instances are solved entirely by dual ascent with no ILP.

## Connectivity cut separation

The directed-cut formulations for HiGHS and Gurobi share the same separator.
Before computing
per-terminal maximum flows, it checks for paths whose arcs each carry enough
capacity to satisfy the connectivity demand. Such terminals need no maximum
flow. Remaining flows skip residual graph traversal when their value already
satisfies the cut, and cut edges are extracted with NumPy array operations.

For near-integral candidates, forward/reverse reachability and disconnected
components can also expose connectivity violations directly. Each cut's capacity
is checked before it is emitted, and duplicate certificates within a round are
removed. Fractional and uncertified demands still use maximum flow. The certificates are valid
connectivity cuts, although they need not be minimum cuts and can change the
solver's search path. Gurobi uses these certificates for incumbent checks, and
HiGHS uses them in its integer cut loop. When LP separation runs, it retains
minimum cuts even at integral relaxations.

On plain directed Steiner problems with at least 256 distinct non-root
terminals, Gurobi uses one binary variable per arc. A single rooted
arborescence can use that variable for edge cost, direction and group
connectivity. The returned `x`, `y1` and `y2` dictionaries reference the
same variables in this case. Gurobi skips optional cuts at LP nodes. In local
runs, computing hundreds of maximum flows per node cost more than the cuts saved in search.
Gurobi still checks every integer candidate. If the violated cuts together
contain more than four times the graph's arc count, it submits cuts of at most
32 arcs to limit memory use. If all are larger, it submits the smallest to
reject the candidate. A final independent check covers every demand. These
empirical thresholds can affect search time and the incumbent at a time
limit. Transformed models and constrained variants keep LP cuts.

The optional native separator batches eight or more pending demands. It
shares the graph topology, keeps separate residual capacities per worker
and returns the cuts in terminal and model arc order. Each search can stop
once it routes the requested flow. If it needs more than 32 augmentations,
SciPy retries that terminal from scratch. Source, back and nested cuts use
the same scaled capacities and tolerances on both paths. See
{doc}`../guide/performance` for thread settings.

## Bound-based graph reduction

```python
# Delete edges proven non-optimal by the dual-ascent reduced costs, then cascade
# the degree reductions — shrinking the model before the solve.
solution = Problem(graph, terminals=terminals, da_reduce=True).get_solution()
```

`da_reduce` is a reduction test: it removes edges *and nodes* that the dual-ascent reduced costs prove cannot appear in any optimal solution (bound-based edge and node elimination) and cascades the degree-1/degree-2 reductions to a fixpoint.
It requires `preprocess=True` (the default), applies to undirected problems only, is skipped under a `budget`/`max_degree` modifier, and preserves the optimum (solutions still map back to the original graph).
It composes with `dual_ascent=True`.

When the last DA reduction pass leaves the graph unchanged, its dual-ascent
result is retained for one use by the solve. The graph structure, costs,
terminal groups, roots, and arc ordering are checked before reuse; changed
inputs cause a fresh computation.

## Heavy graph reductions

```python
# ON by default: Special Distance + long-edge deletion and node replacement,
# interleaved with the degree reductions to a fixpoint.
solution = Problem(graph, terminals=terminals).get_solution()

# Disable them all ...
Problem(graph, terminals=terminals, heavy=False)

# ... or take fine-grained control (each flag defaults to the `heavy` value):
Problem(graph, terminals=terminals, special_distance=True, long_edge=False,
        replace_nodes=False)
```

`heavy` (default True) enables three classic alternative-based reduction tests from the Steiner-tree literature, each of which removes only what is provably compatible with an optimal solution and then cascades the degree-1/degree-2 reductions:

- Special Distance (bottleneck Steiner distance) test — deletes an edge `e = {v, w}` when the bottleneck distance between `v` and `w` through the *terminal distance network* is below `c(e)` (Rehfeldt & Koch, *Math. Prog. B* 197, 2023, Thm 1; surveyed in Ljubić, *Networks* 77, 2021, §4). The bound routes through the two nearest terminals of each endpoint, a strict strengthening of the classic nearest-terminal bound. Steiner tree only (automatically skipped for the multi-group forest, where terminal-hopping would be unsound).
- Long-edge / alternative-path test — deletes an edge when a strictly cheaper detour exists in `G \ e`. Valid for both Steiner tree and forest.
- Node replacement (pseudo-elimination) — eliminates a non-terminal of degree ≤ 4 that provably has degree ≤ 2 in at least one minimum Steiner tree (Rehfeldt & Koch 2023, Prop. 4: the criterion compares the largest terminal-MST weights against the cheapest incident edges), bridging each neighbour pair with the two-edge path cost. Replacement edges are pre-filtered by the Special Distance bound and merged into cheaper parallels, so the graph never grows. Steiner tree only.

For degree three, a local test can succeed even when a distant terminal
makes the global MST bound too expensive. Price each pair of neighbours at
the cheaper of a direct link and its Special Distance bound. With three
positive incident costs, the centre can be replaced when the two cheapest
pair prices sum to at most the cost of the three spokes. Each price bounds
one reconnection between components after removing the star. If both
reconnections passed through the centre, they would pay for a positive
spoke twice, contradicting optimality. Enumeration skips this test.

The tests are implemented with the fast constructions used by state-of-the-art SPG solvers: a single two-label multi-source Dijkstra (terminal Voronoi diagram) plus Mehlhorn's (1988) boundary MST — `O(m + n log n)` rather than one shortest-path tree per terminal — shared by the Special Distance and replacement tests, and one bounded Dijkstra per *vertex* rather than per *edge* for the long-edge test (Rehfeldt & Koch 2023, §2.3). The degree-1/degree-2 cascades run in place off a change-driven worklist.

Terminal bottleneck distances are queried from a tree-path maximum index,
using `O(|T| log |T|)` storage and construction time rather than a quadratic
table. Each lookup takes `O(log |T|)` time; previously computed pairs are not
cached, so memory does not grow quadratically as more pairs are queried.

The optional native extension runs bounded Dijkstra searches in parallel
on graphs with at least 128 vertices, preserving the per-source settlement
limit and breaking ties by insertion order. The portable solver uses SciPy
on graphs with at least 128 nodes and average degree at least four, provided the node
search cap covers the whole graph. Small/sparse graphs and searches where the
cap could bind retain the Python implementation and its existing work limit.

`heavy` requires `preprocess=True` (the default), applies to undirected problems only, is skipped under a `budget`/`max_degree`/`hop_limit` modifier (those variants do not minimise plain edge cost), and preserves the optimum value — solutions still map back to the original graph, though among several equal-cost optima a different one may be returned than with `heavy=False`.
It composes with `da_reduce=True` and `dual_ascent=True`:

```python
Problem(graph, terminals=terminals, da_reduce=True, dual_ascent=True)
```

`dp_aware=True` checks the few-terminal DP limits before each round of
Voronoi searches and again after terminal contractions. It stops expensive
deletions and replacements as soon as the graph fits.

```python
Problem(graph, terminals=terminals, dp_aware=True).get_solution()
```

Plain undirected single-tree inputs with at least 1,500 nodes or edges use this policy
automatically unless the caller configures heavy tests or terminal contraction.
The few-terminal check requires SciPy. After two rounds, if the last round
removed less than a fifth of the combined node and edge count, the solver
also checks for small separators on cores of at least 128 vertices and
12 terminals. It stops when the sum of `3**width` over the elimination
order is at most 100,000. This estimates table sizes. Solve dispatch still
checks the actual work and memory limits.

Enumeration-safe preprocessing and budget, degree or hop constraints disable
this scheduling. `dp_aware=False` retains all requested reduction rounds. Explicit
`da_reduce=True` still runs its separate dual-ascent reduction afterwards.

## Terminal contraction

Four *inclusion* tests run alongside the deletion tests (on by default, `contract_terminals=False` opts out; Steiner tree only):

- Degree-1 terminal contraction — a terminal's sole incident edge is in *every* feasible solution, so it is fixed and the terminal merged into its neighbour.
- Adjacent-terminal contraction — an edge between two terminals that is a cheapest edge incident to one of them is in *at least one* optimal solution (the classic cut-exchange argument), so it is fixed and the terminals merged.
- Nearest Vertex (NV) ([Polzin & Vahdati Daneshmand 1998](https://doi.org/10.1016/S0166-218X(00)00319-X), Obs. 3.2) — a terminal's cheapest incident edge `{t, v'}` is fixed when `c(e') + d(v', tj) ≤ c(e'')` for another terminal `tj` (second-cheapest incident cost `c(e'')`), certified from the two-label Voronoi diagram.
- Short Links (SL) (ibid., Obs. 3.3) — the cheapest edge leaving a terminal's Voronoi region is fixed when every other leaving edge costs at least its full link length `d(t,u) + c(u,w) + d(w, base(w))`; the merged endpoint is *promoted to a terminal*.

Fixing an edge moves its cost out of the reduced model (it is added back to every reported objective) and shrinks the terminal set, which in turn strengthens the Special-Distance and replacement tests — the cascade can solve an instance outright during preprocessing, in which case no solver runs at all.
Solutions still map back to the original graph, and the optimum value is preserved exactly.

The experimental `contract_zero_cost=True` option additionally contracts connected
components of exactly zero-cost edges before the other reductions. It applies
only to plain, nonnegative, undirected single-tree problems, with no budget,
degree or hop modifier, and is off by default. It preserves the optimum value:
reconstruction connects the selected original boundary endpoints and required
terminals inside each used component with zero-cost edges. An unused component
without terminals remains absent. Multiple terminal groups, other transformed
variants and enumeration-safe preprocessing do not use this option. It is
independent of `heavy` and `contract_terminals`; `preprocess=False` disables it on
the plain Steiner path. The classic undirected PCST path also supports this flag
with prize aggregation, as described below.

## Bound-based deletions (BND)

Using the terminals' Voronoi radii (cheapest way to leave each region) and a shortest-path-heuristic upper bound, any node with `d1(v) + d2(v) + Σ smallest (s−2) radii > UB` — and any edge with `c(e) + d1(u) + d1(w) + Σ radii > UB` — is provably not needed in any optimal solution and is deleted ([Polzin & Vahdati Daneshmand 1998](https://doi.org/10.1016/S0166-218X(00)00319-X), Obs. 3.5/3.6).
On by default with the heavy tests; opt out with `bound_based=False`.

## Enumeration-safe preprocessing

The reductions above (heavy, terminal contraction, node replacement) all preserve the optimal value, but three of them — degree-2 contraction against a tied parallel edge, node replacement, and the adjacent-terminal/NV/SL terminal-contraction tests — pick just *one* witness among possibly several tied-optimal alternatives, and structurally discard the rest. That is fine for `get_solution()` (which only ever needs one optimum), but it means these reductions cannot be combined with {py:meth}`~steinerpy.Problem.get_optimal_solutions`, which enumerates *every* tied-optimal tree — see [Enumerating multiple optimal solutions](compatibility.md#enumerating-multiple-optimal-solutions) on the solver-backends page.

```python
# Keep reduction, but only the tests that preserve every tied optimum, so
# every tied-optimal tree can still be enumerated.
problem = Problem(
    graph, terminals=terminals, preprocess=True, enumeration_safe=True
)
pool = problem.get_optimal_solutions()
```

`enumeration_safe` (default False) restricts preprocessing to reductions proven to preserve the *complete set* of optima:

- Special Distance, long-edge and bound-based deletions are unaffected — each is already an exact test (a strict inequality proves the deleted edge/node lies in *no* optimal solution, so there is nothing tied to lose).
- Non-terminal degree-1 removal is unaffected (an optimal tree always excludes a removable degree-1 non-terminal).
- Degree-2 contraction skips a node — leaving it in the graph — exactly when the contracted path *ties* an existing parallel edge, instead of silently keeping only one of the two equal-cost ways to connect through it.
- Node replacement is disabled outright: its non-strict certificate only guarantees *a* replacement reproduces one optimum through the eliminated node, not every tied one.
- Of the terminal-contraction tests, only the forced degree-1 case still fires (a terminal's sole edge has no alternative to lose); the adjacent-terminal, Nearest-Vertex and Short-Links tests are skipped, since each picks one edge among possibly several that equally satisfy its inclusion test.

Because it gives up real reduction power to make that guarantee, `enumeration_safe` is opt-in rather than folded into `heavy` — use it specifically ahead of `get_optimal_solutions()`, not as a general-purpose default.

For classic tree/forest preprocessing, two restrictions apply:

- Edge weights must be strictly positive. The tied-optimum-preservation argument (like the sound deletion tests generally) assumes positive costs; constructing with `enumeration_safe=True` and a non-positive edge weight raises `ValueError`.
- `get_optimal_solutions()` does not support `preprocess=True` together with `max_degree` or `hop_limit` (`NotImplementedError`): the structural degree-1/degree-2 fixpoint always runs regardless of these modifiers and is not degree- or hop-aware, so a contraction could silently map back to a solution that violates the constraint. Use `preprocess=False` for degree- or hop-constrained enumeration.

## Few-terminal dynamic program

For a plain (undirected, single-group, unconstrained) Steiner tree with few terminals, the exact [Dreyfus–Wagner (1971)](https://doi.org/10.1002/net.3230010302) dynamic program — in the [Erickson–Monma–Veinott (1987)](https://doi.org/10.1287/moor.12.4.634) formulation — solves the reduced instance outright, bypassing the ILP entirely.
This is the reductions + DP recipe of the winning PACE 2018 solvers; it is `O(3^k)` in the terminal count `k` but only linearithmic in the graph size, so its usefulness depends strongly on the terminal count.

The portable solver considers up to 11 reduced terminals. With the optional
native extension the default is 12, increasing up to 16 on smaller graphs.
The dispatcher compares the estimated merge work `n * 3**(k - 1)` with that
of a 12-terminal table at the memory limit. An explicit
`STEINERPY_DW_MAX_TERMINALS` overrides the terminal limit. Zero disables DP.
Both versions limit automatic selection to 50 million label entries,
counted as `(n + 1) * 2**(k - 1)`.

The native forward pass releases the Python interpreter lock. Subsets of the
same cardinality have disjoint output rows and depend only on earlier layers.
Each worker merges complementary subsets and propagates shortest distances
using a private heap. The solver joins all workers before advancing a layer.
Both versions reconstruct the tree using the same SciPy predecessors and
split order. The DP does not enforce `time_limit` internally.

Compatible legacy terminal-leaf and rectilinear adapters can also use this
path. General feature composition and group problems use their own formulations.

## Small separators

After the few-terminal test, a plain exact tree solve can eliminate vertices
one at a time. An eliminated region records the cheapest forest for each
way to connect its remaining boundary vertices. The algorithm keeps one
terminal until the end. Every component must retain contact with the boundary
until it reaches that terminal. A binary matrix of cuts lets the solver
discard redundant partitions while preserving a cheapest completion.

This path needs a connected simple undirected graph with nonnegative integer
costs, at least 12 remaining terminals, at most 2,048 vertices and at most
4,096 edges. It requires preprocessing and `heavy=True`. Enumeration-safe
mode, the explicit dual-ascent solve and the selected uniform node
model keep their existing paths. `STEINERPY_DW_MAX_TERMINALS=0` disables it.

The elimination order allows up to nine remaining neighbours per vertex.
If the order fails and at most one vertex in eight is a terminal, two
dual ascents can expose smaller separators. Each terminal grows until
the root or a later terminal reaches it through saturated arcs. Both
orientations of an edge must exceed the incumbent bound for the same
root before the solver removes that edge. This pass uses a private graph
and requires total edge cost below `2**53` for exact integer sums in doubles.
The solver can first improve the incumbent by optimizing over edges on
zero-reduced-cost walks from the root to terminals. A tree from that
restricted graph supplies an upper bound only.

In heuristic mode, a trial on the full reduced graph uses at most 100,000
state pairs when estimated table sizes sum to at most 30,000. Completion
proves optimality and saves the shortest-path searches on the original
graph. For larger estimates the solver can try the restricted graph with
the same pair cap. The dual lower bound still determines the gap.

The solver limits joins to two million pairs in total, checks intermediate
table sizes, and checks elapsed time against a quarter of the solve allowance.
These checks are cooperative. An unfinished attempt returns no partial tree.
The requested backend receives the original reduced graph and the remaining
time. The separator algorithm runs in Python with or without the native build.

For connected graphs with 2,049–8,192 vertices, up to 32,768 edges and
12–256 terminals, the default exact path can prepare an incumbent before
the root LP when the solve allowance is at least five seconds. It runs dual
ascent without storing cuts and lifts a terminal MST using the predecessor
paths in the Voronoi regions. Both backends receive the start and the
remaining solve time. If search stops early, the better feasible tree
survives with a gap computed from the independent dual bound. Setting
`STEINERPY_DW_MAX_TERMINALS=0` also skips this automatic exact start.

(uniform-edge-costs)=
## Uniform edge costs

Plain Steiner trees with uniform positive edge costs can automatically use a
node-variable MIP on HiGHS and Gurobi when the earlier preprocessing,
decomposition, and few-terminal DP paths have not already solved the instance.
This implements the uniform-cost idea of [Fischetti et al. (2017), *Thinning out Steiner trees:
a node-based model for uniform edge costs*](https://doi.org/10.1007/s12532-016-0111-0).
The model minimizes the number of selected vertices: a connected selection
admits a spanning tree with one fewer edge. The returned tree is decoded into
original edges, and its objective uses the original edge costs.

Eligibility is checked on the current working graph: it must be a simple,
undirected graph without self-loops, with one terminal group and finite,
strictly positive edge costs that are exactly equal. Missing costs default to
`1`, and the configured `weight` attribute is respected. Preprocessing can
destroy uniformity by summing costs during contraction; the directed-cut
formulation remains available in that case. Forests, constrained and
transformed variants, and solves with `dual_ascent`, `primal_local_search`, or
`implied_profit` enabled retain their existing paths.

Within this eligible domain, the default selection rule uses the node model
in either of these cases:

- The subgraph induced by the terminals is connected. Its spanning tree
  attains the lower bound of `k - 1` edges for `k` distinct terminals.
- After ignoring components without terminals and repeatedly removing
  nonterminal leaves, all terminals lie in one component, every remaining edge
  joins a terminal to a nonterminal, and there are at least five edges per
  remaining nonterminal on average.

Other eligible instances retain the existing formulation. The component and
leaf checks only guide selection; they do not change the working graph or its
original-edge mapping. The threshold of five is an empirical choice from 64
discovery and challenge cases, not a threshold from the paper or a guarantee
that the node model is faster. The
[selection report](https://github.com/berendmarkhorst/SteinerPy/blob/main/benchmarks/reports/uniform-selection/README.md)
documents the rule, its supporting evidence, and the independent validation protocol.

```python
import networkx as nx
from steinerpy import Problem

graph = nx.grid_graph((2,) * 5, periodic=(False,) * 5)  # 5-dimensional hypercube
terminals = [node for node in graph if sum(node) % 2 == 0]
# Sixteen terminals exceed the portable DP limit. With the optional
# extension, set STEINERPY_DW_MAX_TERMINALS=0 to exercise the node model.
problem = Problem(graph, terminals=terminals, preprocess=False)
solution = problem.get_solution(solver="highs")
assert solution.gap == 0.0
print(solution.objective, solution.edges)
```

HiGHS repeatedly solves the integer model and adds node-separator cuts for
disconnected selections. Gurobi adds these cuts lazily at integer incumbents.
This path does not separate fractional node cuts. Both backends independently
check the final selection before returning it; an interrupted solve with a
valid incumbent reports `gap == float("inf")`.

The `STEINERPY_UNIFORM_NODE_MODEL` environment variable controls selection:

| Value | Behavior |
|---|---|
| Unset or `auto` | Apply the structural rule above. |
| `0` | Disable the node model and retain the existing solver paths. |
| `1` | Force the node model whenever it is mathematically eligible. |

The override does not bypass earlier exact shortcuts or the eligibility and
option exclusions above. Public method signatures and solution types are
unchanged, and `get_optimal_solutions()`
continues to enumerate edge selections using its existing formulation.

## Cut-separation accelerators

The directed-cut formulation enforces connectivity lazily with directed Steiner cuts found by minimum-cut separation.
Three classic accelerators are applied automatically (no flags needed):

- LP-first separation ([Koch & Martin 1998](<https://doi.org/10.1002/(SICI)1097-0037(199810)32:3%3C207::AID-NET5%3E3.0.CO;2-O>)) — HiGHS first solves LP relaxations to collect cuts that strengthen subsequent MIP solves. Tune or disable this with `STEINERPY_LP_CUT_ROUNDS` (default `50`, `0` disables). Gurobi uses the [callback policy above](#connectivity-cut-separation).
- Creep flows and back cuts ([Schmidt, Zey & Margot 2021](https://doi.org/10.1007/s10107-019-01460-6), §4.1) — bias each minimum cut towards few arcs, and add the terminal-side cut alongside the root-side one.
- Nested cuts ([Koch & Martin 1998](<https://doi.org/10.1002/(SICI)1097-0037(199810)32:3%3C207::AID-NET5%3E3.0.CO;2-O>)) — after a violated cut is found, its arcs are saturated and the max-flow re-run, yielding a second, structurally different violated cut per round. Extra max-flows are spent only on violated terminals. Tune or disable with the `STEINERPY_NESTED_CUTS` environment variable (default `1`, `0` disables; higher values add more cuts per round but grow the model faster than they save re-solve rounds on the HiGHS path).

All of these change only how fast the cut loop converges, never the optimum.

An experimental HiGHS cut purger is also available. Set
`STEINERPY_CUT_PURGE_AGE` to a positive number (for example `3`, `5`, or `10`)
to remove generated cuts that have positive slack for that many consecutive
re-solves. A deleted valid inequality remains discoverable by normal separation
if it becomes violated again. The default is `0` (disabled): aggressive values
can churn rows and be much slower on some instances. Structural constraints and
dual-ascent seed cuts are never purged. The policy follows the cut-purging
experiment of [Schmidt, Zey & Margot (2021)](https://doi.org/10.1007/s10107-019-01460-6),
Section 5.1.1, and works with LP-first and nested-cut separation.

After a HiGHS solve on this path, `problem.implementation.cut_stats` reports
generated/active/purged and reintroduced cuts, active and peak model rows, separation rounds, and separate
LP/MIP re-solve times. Use `benchmarks/benchmark_phase1.py --feature cut` for
the fixed-seed age sweep. Cut purging remains off by default until representative
instance suites show a robust benefit.

## Heuristic-only mode

For a heuristic solution with a bound, pass `exact=False`:

```python
# Return the dual-ascent primal directly — no ILP is built or solved.
solution = Problem(graph, terminals=terminals).get_solution(exact=False)

print(solution.objective)  # heuristic tree weight (an upper bound on the optimum)
print(solution.gap)        # PROVEN optimality gap: 0.0 == provably optimal
```

Unlike a pure heuristic, the returned `Solution.gap` is a valid optimality certificate: `gap == 0.0` means the heuristic tree is provably optimal, and a positive gap bounds how far it could be from the optimum — something `networkx.steiner_tree` (which gives no lower bound) cannot provide.
It is supported for plain Steiner tree/forest and directed problems, and raises `NotImplementedError` for the budget/degree-constrained variants.
The default is `exact=True`; time limits can still interrupt the proof.

### Experimental primal portfolio

Two stronger, independently switchable candidates are available for plain
undirected, single-group trees:

```python
problem = Problem(
    graph,
    terminals=terminals,
    primal_local_search=True,  # vertex elimination + key-path exchange
    implied_profit=True,       # implied-profit shortest-path candidates
)
solution = problem.get_solution(dual_ascent=True)
print(problem.implementation.heuristic_stats)
```

`primal_local_search` implements the vertex-elimination and key-path-exchange
neighborhoods of Uchoa & Werneck (2012). `implied_profit` implements the
shortest-path bias in Rehfeldt & Koch (2023), Section 5.1.1, equations (28–29).
Both flags are off by default pending broader benchmarks. Enabling either
also enables the dual-ascent pipeline so the best candidate can strengthen the
objective cutoff, reduced-cost fixing, the `LB == UB` early exit, and the MIP
warm start. Every candidate is checked for terminal connectivity, and a local
move is accepted only when it strictly lowers the objective. The dual lower
bound remains unchanged, so exactness and the meaning of `Solution.gap` do not
change.

The same flags may be passed to `get_solution(...)` to override the constructor
setting for one call. `problem.implementation.heuristic_stats` reports the
separate portfolio runtime, before/after objectives, candidate count, and
accepted local moves.

## Prize-collecting / MWCSP acceleration

Feature-based `Problem(graph, node_prizes=...)` and
`Problem(graph, node_weights=...)` use the general composition model.
The classic prize and maximum-weight accelerators require the explicit
`variant=` adapters shown below. Those adapters default to the legacy
penalty/Big-M flow ILP; their objective conventions differ from feature-based
composition (see {ref}`objective-conventions`).

For the classic forgo-prize PCSTP (and the MWCSP), `pc_transform=True`
transforms the problem to a rooted Steiner arborescence and reuses dual ascent
and directed cuts, following Rehfeldt & Koch (MWCSP 2019; PCSTP 2020):

```python
# Exact, accelerated (often proves optimality without any ILP):
problem = Problem(
    graph, variant="prize_collecting", terminals=[root],
    node_prizes=node_prizes, penalty_cost=0,
)
sol = problem.get_solution(pc_transform=True)

# Heuristic-only: dual-ascent primal, no ILP, with a PROVEN optimality gap:
sol = problem.get_solution(exact=False)

# Contract zero-cost components and sum their prizes before the SAP transform:
sol = Problem(
    graph, variant="prize_collecting", terminals=[root],
    node_prizes=node_prizes, penalty_cost=0, contract_zero_cost=True,
).get_solution(pc_transform=True)

# Historical prize-constrained-distance (PCD) edge reduction:
sol = Problem(
    graph, variant="prize_collecting", terminals=[root],
    node_prizes=node_prizes, penalty_cost=0, pc_reduce=True,
).get_solution(pc_transform=True)

# Experimental terminal-regions lower bounds + edge deletion:
sol = Problem(
    graph, variant="prize_collecting", terminals=[root],
    node_prizes=node_prizes, penalty_cost=0,
    pc_reduce="pcd+trd",
).get_solution(pc_transform=True)

# Also delete certified zero-prize nodes:
sol = Problem(
    graph, variant="prize_collecting", terminals=[root],
    node_prizes=node_prizes, penalty_cost=0,
    pc_reduce="pcd+trd+nodes",
).get_solution(pc_transform=True)

# MWCSP uses the exact MWCSP -> PCSTP -> SAP mapping:
sol = Problem(
    graph, variant="max_weight_connected", node_weights=node_weights,
).get_solution(pc_transform=True)
```

These accelerators are off by default (the penalty ILP is unchanged) and gated to the classic forgo-prize objective: a `penalty_budget`, multiple terminal groups, or a non-zero `penalty_cost` raises `NotImplementedError` (use the default penalty ILP for those).

Exact transform solves retain the same refined heuristic portfolio used by
`exact=False`, replacing it only when the exact solver finds a cheaper PCST
solution. A timeout or missing solver incumbent therefore preserves the best
available tree. Reported gaps use the retained tree and the available lower
bound, translated from the SAP objective.

For classic undirected PCST, `contract_zero_cost=True` contracts components of
exactly zero-cost edges and sums their nonnegative prizes. It works with
`pc_transform=True` and `exact=False`, independently of ordinary `preprocess`
(which remains disabled for prizes), and can be combined with `pc_reduce`.
Only selected components are expanded, including a component selected without
any paid edge. `solution.edges` and `solution.selected_nodes` refer to the
original graph; `selected_edges` describes the quotient graph. The option is
off by default and does not contract directed, multigraph, MWCSP, legacy penalty,
degree/budget/hop-constrained, or enumeration-safe problems.

`pc_reduce=True` and `pc_reduce="pcd"` retain the historical PCD stack.
`"pcd+trd"` adds the terminal-regions decomposition and Proposition 12
mandatory-vertex lower bound of Rehfeldt & Koch (2020); an edge bound is obtained
by subdividing the edge with a zero-prize mandatory vertex, an objective-
preserving equivalent graph. `"pcd+trd+nodes"` additionally deletes lower-bound-
certified zero-prize nodes. Prize-carrying nodes are reported as protected
and retained because the legacy graph representation has no deletion offset for
their forgone prize. User-supplied terminals are protected as well. Every bound
deletion uses a strict `LB > UB` comparison.

`problem.implementation.pc_reduction_stats` reports preprocessing time, passes,
edge/node counts by test, protected prize nodes, and the feasible upper bound. Run
`benchmarks/benchmark_phase1.py --feature pc` to compare all four stacks.
The terminal-regions stacks remain experimental and off by default pending
representative PCSPG/MWCS benchmark results.

## Research reports

The [Phase 1 report](https://github.com/berendmarkhorst/SteinerPy/blob/main/benchmarks/reports/phase1/README.md)
records the experiments behind the optional primal portfolio, prize reductions,
and cut purging. It is a historical record, not a list of current defaults.
