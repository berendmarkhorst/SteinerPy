# Performance features

Start with the default solve and a time limit. If it is too slow, compare one
setting at a time on representative inputs, checking both runtime and
`solution.gap`. The best settings depend on the model and graph.

```python
from steinerpy import Problem

problem = Problem(graph, terminals=terminals)
solution = problem.get_solution(time_limit=60)
```

## Defaults and applicability

Plain undirected tree/forest problems enable preprocessing by default. This
removes or contracts parts of the graph while preserving the optimum value;
returned edges refer to the original graph. A different tree may be returned
when several trees have the same cost.

These defaults do not describe every composition. Group choices, node costs,
rewards, direction, and resource constraints can select other formulations.
Composed preprocessing, when enabled, uses resource filtering or compatible
classic reductions. Classic accelerator flags are not generally supported by
those strategies. See the [compatibility reference](../reference/compatibility.md)
for restrictions.

| Setting | Default on the classic path | Use |
|---|---|---|
| `preprocess` | `True` for undirected tree/forest | Reduce the graph before solving. |
| `heavy` | `True` | Enable additional reductions when applicable. Requires preprocessing. |
| `dp_aware` | Automatic on plain trees with at least 1,500 nodes or edges | Stop heavy tests when the graph fits the few-terminal DP or has cheap small separators. Use `False` to retain all requested tests. |
| `contract_zero_cost` | `False` | Experimentally contract zero-cost components of a plain single-tree problem, or aggregate their prizes on the classic undirected PCST transform/heuristic path. |
| `dual_ascent` | `False` | Compute a lower bound and candidate solution before the exact solve. |
| `da_reduce` | `False` | Use dual-ascent bounds to reduce an undirected graph. Requires preprocessing. |
| `exact` (solve argument) | `True` | Search for and prove an optimum, subject to the time limit. |

Plain trees with few terminals can use the Dreyfus–Wagner dynamic program
automatically. With many terminals, an exact solve can still avoid the
mixed integer model if the reduced graph separates into small pieces.
This second dynamic program uses integer edge costs and runs in Python.
It limits the amount of work and falls back to the requested solver if
the tables grow too large. See the [separator limits](../reference/algorithms.md#small-separators).
Set `STEINERPY_DW_MAX_TERMINALS=0` to skip both dynamic programs.

## Try dual ascent

For a plain tree or forest, compare the default solve with:

```python
problem = Problem(graph, terminals=terminals, dual_ascent=True)
solution = problem.get_solution(time_limit=60)
```

Dual ascent may reduce the remaining work, or prove optimality before a mixed
integer model is needed. Its overhead may also exceed the time saved.
On compatible undirected problems, add `da_reduce=True` to use its bounds for
graph reduction. Budget and degree constraints disable these classic
accelerators; other formulations have their own restrictions.

## Accept a heuristic solution

For plain tree/forest and directed problems, `exact=False` returns a heuristic
solution with a bound:

```python
solution = Problem(graph, terminals=terminals).get_solution(exact=False)
print(solution.objective, solution.gap)
```

A zero gap still proves optimality. A positive gap measures the difference
from the bound. On undirected trees, the solver can skip extra candidates
when the mapped solution already meets the bound. For larger terminal sets
on NetworkX 3.5 and later, it uses a terminal spanning tree to limit how far
Kou's shortest-path searches need to go. For positive integral costs with
unambiguous tie ordering, the solver can first select the terminal pairs
on the tree and then reconstruct just those paths. On single undirected
trees with at least 12 remaining terminals, the heuristic also tries
growing regions from high-degree terminals. A bounded separator DP can
improve the candidate or prove the optimum on a narrow graph. Preprocessing
can change which tree the heuristic finds and how tight its bound is.

For general feature composition and budget or degree constraints, `exact=False`
stops the constrained solver after a feasible incumbent. This can leave the
gap unknown and may connect only mandatory roots. See {doc}`solvers` for details.

## Threads and repeated measurements

The portable solver uses SciPy for the few-terminal dynamic program (DP)
and for maximum flows. To enable the optional threaded kernels, run the
following from a SteinerPy source checkout with a C++17 compiler and Python
development headers. The build installs its own pybind11 build dependency.

```sh
python -m pip install ./native
```

```python
solution = Problem(graph, terminals=terminals).get_solution(threads=4)
```

The extension shares the label table among workers on eligible exact trees.
It can also check several connectivity demands in parallel on the HiGHS and
Gurobi cut formulations, and it accelerates long-edge reductions during
construction.

- `threads` takes precedence over `STEINERPY_THREADS`. Native DP uses at most
  eight threads, defaults to at most four, and runs small tables serially.
- `STEINERPY_SEP_THREADS` overrides the separation worker count. Native cut
  batches use up to eight workers from the specified solver budget. Without
  a budget or without the extension, separation defaults to one. For example,
  `STEINERPY_SEP_THREADS=4` with `threads=1` isolates the effect of separation.
- `STEINERPY_REDUCE_JOBS` controls long-edge searches during construction.
  The extension shares the graph across up to eight threads. By default
  it uses one below 1,500 vertices. The portable path can use processes.
  For many simultaneous solves, start with `STEINERPY_REDUCE_JOBS=1` and
  `STEINERPY_ASCENT_JOBS=1` to avoid oversubscribing the host.

Compare thread counts in fresh processes. Some HiGHS builds keep their global
scheduler at the first thread count used. Record timeouts, peak memory and
solution quality alongside wall time. Dreyfus–Wagner does not enforce a solver deadline
internally. Use an external timeout if the entire call must finish by a deadline.

## Enumeration and advanced settings

For classic optimal-solution enumeration, use `preprocess=False` or the supported
`enumeration_safe=True` setting so reductions do not discard tied optima.
The latter requires positive edge costs; classic degree/hop-constrained
enumeration requires preprocessing off. See
[enumeration details](../reference/compatibility.md#enumerating-multiple-optimal-solutions).

Prize transformations, experimental primal searches, cut purging, and individual
reduction switches are described in {doc}`../reference/algorithms`. They are
specialised settings, not a recommended bundle. Published measurements and their
conditions are listed in {doc}`benchmarks`.

## Detailed reference

<span id="dual-ascent-accelerator"></span>

- [Dual-ascent accelerator](../reference/algorithms.md#dual-ascent-accelerator)

<span id="connectivity-cut-separation"></span>

- [Connectivity cut separation](../reference/algorithms.md#connectivity-cut-separation)

<span id="bound-based-graph-reduction"></span>

- [Bound-based graph reduction](../reference/algorithms.md#bound-based-graph-reduction)

<span id="heavy-graph-reductions"></span>

- [Heavy graph reductions](../reference/algorithms.md#heavy-graph-reductions)

<span id="terminal-contraction"></span>

- [Terminal contraction](../reference/algorithms.md#terminal-contraction)

<span id="bound-based-deletions-bnd"></span>

- [Bound-based deletions (BND)](../reference/algorithms.md#bound-based-deletions-bnd)

<span id="enumeration-safe-preprocessing"></span>

- [Enumeration-safe preprocessing](../reference/algorithms.md#enumeration-safe-preprocessing)

<span id="few-terminal-dynamic-program"></span>

- [Few-terminal dynamic program](../reference/algorithms.md#few-terminal-dynamic-program)

<span id="cut-separation-accelerators"></span>

- [Cut-separation accelerators](../reference/algorithms.md#cut-separation-accelerators)

<span id="heuristic-only-mode"></span>

- [Heuristic-only mode](../reference/algorithms.md#heuristic-only-mode)

<span id="experimental-primal-portfolio"></span>

- [Experimental primal portfolio](../reference/algorithms.md#experimental-primal-portfolio)

<span id="prize-collecting-mwcsp-acceleration"></span>

- [Prize-collecting / MWCSP acceleration](../reference/algorithms.md#prize-collecting--mwcsp-acceleration)
