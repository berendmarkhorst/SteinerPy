# Runtime and memory across SteinerPy variants

This first pass measures HiGHS and graph algorithms at `1f7c044`. See the
[follow-up](large.md) for Gurobi and larger heuristic instances.
The [threading study](threads.md) compares optional native kernels, the
portable solver and historical SCIP-Jack measurements on PACE inputs.
The [reduction study](reductions.md) measures stronger node replacement,
dual bounds and exact vertex elimination on graphs with many terminals.
The [scheduling study](scheduling.md) measures earlier DP dispatch, threaded
reductions, stronger formulations and a same-host SCIP-Jack comparison.

The largest end-to-end gain came from batching work at the Python–HiGHS boundary.
On a 1,001-node star, a node-weighted solve fell from 1.13 s to 180 ms.
The largest memory saving came from discarding residual partitions as each
terminal was processed. On the isolated cut test below, peak process memory
fell from 121.5 to 72.5 MiB. Most small solves used about the same memory.

[All 50 paired results](comparison.csv) cover the 13 names in `Problem.variants`,
forest, degree and edge-budget cases, the prize transformation, four feature
combinations and four larger inputs. Each ran in both exact and first-feasible
mode. **Objectives, gaps and any reported total costs matched across revisions
in every pair.** All exact cases had zero gap. Compare results within a mode,
since first-feasible solves can return different selections and bounds.

| Public solve | Mode | Before (ms) | After (ms) | Before / after peak RSS (MiB) |
|---|---|---:|---:|---:|
| Node weights, 1,001 nodes | Exact | 1,128.9 | 180.3 | 113.4 / 111.4 |
| Edge budget, 1,001 nodes | Exact | 480.4 | 262.5 | 104.5 / 104.7 |
| Directed, 400 nodes, 199 non-root terminals | Exact | 3,065.7 | 2,189.7 | 151.6 / 145.1 |
| Same directed graph | First feasible | 12.29 | 6.49 | 80.7 / 80.7 |
| Tree, 400 nodes, 11 terminals | Exact | 113.9 | 95.4 | 83.6 / 83.6 |
| Rectilinear, 10 points | Exact | 22.2 | 18.3 | 80.0 / 79.8 |
| Prizes, forest and node costs | Exact | 157.4 | 156.0 | 95.8 / 95.4 |

One graph per case is a diagnostic sample. Differences under a few milliseconds
can reflect timing noise. The first-feasible forest, for example, went from
1.47 to 1.77 ms. The [earlier composition study](../composition-profile/README.md)
also found that backend optimization dominates some combined models.

## What the profiles showed

- **HiGHS.** The large node-weighted case made 6,002 scalar value reads
  (468 ms in cProfile). Each fetched all column values. Extraction now uses
  a single vector per pass and refreshes it after a solve. Switching 10,000
  columns to continuous and back took 343 ms individually versus 0.75 ms
  with the bulk setters in a separate seven-repeat median. The LP and integer
  phases still use exactly the same columns.
- **Cut separation.** The large directed solve made 3,365 max-flow calls on
  both revisions. Profiled separation time fell from 2.83 to 2.10 s. Boolean
  masks go directly to crossing arc indices. Nested cuts skip unused reverse
  traversals. Workers return cuts in task order without retaining all node sets.
- **Dual ascent.** In first-feasible mode on that graph, 537 repeated searches
  accounted for 26.7 ms of the 35.8 ms profiled ascent. Growing root reachability
  and the current terminal's ancestor set incrementally reduced it to 6.8 ms.
- **Few-terminal dynamic programming.** Real and virtual sources share a
  sparse matrix. Merges reuse the virtual row and one scratch array, visiting
  each unordered split once. On a dense 800-node, 40,000-edge, six-terminal
  graph, peak allocations traced during the DP fell from 7.35 to 5.19 MiB.

## Measurement and reproduction

Baseline `f2476f5`, macOS 26.6.2 arm64, Python 3.13.4, HiGHS 1.12.0,
NetworkX 3.5, NumPy 2.4.2 and SciPy 1.17.0. Each case and revision used a
fresh process, one HiGHS thread and a 10 s solver limit. RSS includes imports
and input generation through the first solve. Wall times are medians of five
subsequent exact or three first-feasible runs, including construction and
decoding. Input generation, garbage collection between trials and a separate
cProfile run are outside the timer. Revision order alternated by case and
reversed between modes. The CSV uses `inf` for unknown gaps and leaves
`total_cost` blank when the result type omits it.

Run from the branch checkout. Use `--case NAME` to alternate individual cases
or omit it to run a full sweep. Profile files can be inspected with `pstats`.

```sh
base=$(mktemp -d)
git archive f2476f5 steinerpy | tar -xf - -C "$base"
export PYTHONHASHSEED=0 STEINERPY_THREADS=1
python3 -m benchmarks.profiling.profile_variants --source-root "$base" --repeats 5 --profiles "$base/exact"
python3 -m benchmarks.profiling.profile_variants --repeats 5 --profiles "$base/branch-exact"
python3 -m benchmarks.profiling.profile_variants --source-root "$base" --feasible --profiles "$base/feasible"
python3 -m benchmarks.profiling.profile_variants --feasible --profiles "$base/branch-feasible"
```

Repeating the five-trial node-weighted star test with Python 3.12.12,
HiGHS 1.15.0, NetworkX 3.6.1, NumPy 2.5.3 and SciPy 1.18.1 took 1,074 ms
before and 175 ms after. Both revisions returned objective 11 with zero gap.

Additional checks used three fresh processes per revision for each kernel.

- On a directed path of 4,000 nodes, `find_violated_cuts_from_values` with
  root 0, sinks 20, 40, …, 3980, every arc at 0.5 and unit demand produced
  the same 597 ordered cuts. Median time fell from 154 to 106 ms.
- The [ascent path benchmark](../heuristic-memory-local/measure.py) at
  `4000 none` fell from 994 to 3.0 ms with the same bound of 3,999.
- For the dense DP case, use `nx.gnm_random_graph(800, 40000, seed=42)`.
  Assign edge weights from `random.Random(42).randint(1, 9)` in edge order,
  then sample six nodes from the same generator. Start `tracemalloc` after
  input generation. Both revisions returned the same tree of cost 9.

Separate single-run checks on local SteinLib c01, d05 and d15 matched the
[known optima](../../optima.py) of 85, 3,250 and 1,116 respectively. Both
revisions returned zero gaps, connected all terminals, and matched the cost
recomputed from original edges.

During this pass six benchmark tests failed on NetworkX 3.5 in `grid_graph`
on both revisions. The [follow-up](large.md) fixes the generators. The
profile cases above do not use that generator.
