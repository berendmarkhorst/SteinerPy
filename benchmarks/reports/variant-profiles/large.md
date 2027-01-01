# Gurobi and larger heuristic instances

The [17 comparisons](large.csv) use the [first profiling pass](README.md) at
`1f7c044` as the baseline. All 16 pairs with results on both revisions have
matching objectives and gaps. On the 1,000-node directed instance, only the
updated solver found an incumbent within the 10-second solver limit.

| Instance | Mode | Before (ms) | After (ms) | Peak RSS before / after (MiB) |
|---|---|---:|---:|---:|
| SteinLib d15 | Graph heuristic | 2,026 | 456 | 165 / 107 |
| SteinLib d20 | Graph heuristic | 15,904 | 662 | 1,192 / 133 |
| Tree, 2,000 nodes, 200 terminals | Graph heuristic | 895 | 228 | 110 / 103 |
| Directed, 8,000 nodes, 3,999 non-root terminals | Graph heuristic | 287 | 145 | 139 / 133 |
| Directed prizes, 8,000 nodes | Graph heuristic | 612 | 250 | 172 / 168 |
| Edge budget, 5,001 nodes | First Gurobi incumbent | 633 | 316 | 174 / 174 |
| Node weights, 5,001 nodes | Exact Gurobi | 646 | 496 | 331 / 331 |
| Directed, 600 nodes, 299 non-root terminals | Exact Gurobi | 761 | 254 | 169 / 147 |
| Directed, 1,000 nodes, 499 non-root terminals | Exact Gurobi | No incumbent at 10 s | 2,377 | — / 302 |
| SteinLib d15 | Exact Gurobi | 486 | 247 | 139 / 120 |
| SteinLib d20 | Exact solve | 7,884 | 391 | 869 / 152 |

The timing includes construction, preprocessing and reconstruction. The
largest gain on d20 comes from restoring original edges after contractions.
Results depend on the input. SteinLib c13 changed little, and the 5,001-node
star models used about the same peak memory.

On the 1,000-node directed instance, Gurobi 12 proved the optimum of 2,840.
A separate run with Gurobi 13.0.2 and NetworkX 3.6.1 also proved 2,840 in
4.14 seconds (357 MiB). Its baseline reached the same 10-second limit
without an incumbent.

## What changed

- **Reconstruction.** On d20, cProfile recorded 14.6 million calls to expand
  shared contractions. A stack walks each contraction once in depth-first
  order, including fixed edges. A separate exact check matched all 533
  original edges in order.
- **Graph heuristics.** On d15, Kou took 2.99 of 4.41 profiled seconds.
  The longest edge of a terminal spanning tree bounds the distances needed
  by Kruskal. Searching up to that distance retains ties and avoids storing
  paths for more distant terminal pairs. The unrestricted implementation
  remains available if rounding disconnects the closure. A large cutoff can
  still produce a dense closure. Dual ascent reuses graph arrays across roots
  and stops tracing a predecessor path when it joins a selected path.
- **Gurobi.** Linear rows use the linear-constraint API. Callbacks read whole
  variable dictionaries. Integer separation reuses the converted reverse
  graph, skips redundant singleton searches and checks duplicate cuts before
  materializing their arcs.
- **Many terminals.** On a 1,000-node directed graph, 3,890 maximum-flow
  calls consumed 3.94 seconds during a six-second profile. Omitting optional
  LP cuts improved these directed cases but slowed c13 in a pilot. The change
  applies only to plain directed instances with at least 256 distinct non-root
  terminals. Dense batches of integer cuts also consumed substantial memory.
  When a batch contains more than four times as many arc entries as the graph,
  the callback submits the cuts with at most 32 arcs, or the shortest one if
  all exceed 32. Every violating incumbent still receives a lazy constraint.
  The final connectivity check is independent and unrestricted.

The thresholds are empirical. In exploratory runs with the same graph family
and other seeds, some cases still timed out. Changing cut selection can change
search order and the solution reached at a deadline.

## Interpreting `exact=False`

The public calls request Gurobi. Eligible trees, directed problems and classic
prize cases run graph heuristics without an optimizer. Constrained models
stop at a feasible incumbent. On d15 the heuristic returned 1,123 with a
1.42% certified gap and the exact optimum was 1,116. The budget star returned
only the root in first-feasible mode on both revisions, versus five terminals
in exact mode. A fast first solution can still be poor. In the CSV, `inf`
means an unknown gap.

## Reproduction

The runs used macOS arm64, Python 3.13.4, Gurobi 12.0.2, NetworkX 3.5,
NumPy 2.4.2 and SciPy 1.17.0. Each revision ran in its own process with
one solver thread. Order alternated between pairs. Peak RSS includes imports
and graph generation through the first solve. Wall times exclude input
generation, profiling and garbage collection between trials. They are medians
of three subsequent solves, except for one timed solve on d20 and two on the
1,000-node directed case. The latter baseline stopped on its initial solve.
The blank cells record that timeout.

From the branch checkout, use a licensed Gurobi installation and local
[SteinLib inputs](../../README.md). Replace the case, size and repeat count
from the CSV. Use `--feasible` for the rows marked `feasible`.

```sh
base=$(mktemp -d)
git archive 1f7c044 steinerpy | tar -xf - -C "$base"
export PYTHONHASHSEED=0 STEINERPY_THREADS=1
for source in "$base" .; do
  python3 -m benchmarks.profiling.profile_variants --solver gurobi --source-root "$source" --case many-terminals --size 600
  python3 -m benchmarks.profiling.profile_variants --solver gurobi --source-root "$source" --case large-tree --size 2000 --feasible
  python3 -m benchmarks.profiling.profile_variants --solver gurobi --source-root "$source" --case benchmarks/data/D/d15.stp --feasible
done
```

Pass `--profiles DIRECTORY` to capture a separate cProfile run. Use a
different directory for each mode, size and revision to keep the files.

## Compatibility checks

The full suite passed on NetworkX 3.5 with Gurobi 12.0.2 and NetworkX
3.6.1 with Gurobi 13.0.2 (4,345 passed, 26 skipped on each). We also ran
all 25 profiling cases in both modes on both installations and checked
connectivity, edge costs and known optima on c13, d05, d15 and d20.
First incumbents vary by solver version. On the small node-weighted case,
Gurobi 12 stopped at 62 and Gurobi 13 reached the optimum of 42.

NetworkX 3.5 on Python 3.13 can fail in `grid_graph` when `periodic` is a
single boolean. The benchmark generators now pass one flag per axis. The
20 affected fixtures retained node, edge and terminal ordering across
NetworkX 3.1, 3.5 and 3.6.1.

Gurobi 13 also exposed a pre-existing first-incumbent issue in group models
with node costs. A disconnected cycle can contribute to the solver objective.
For unproven incumbents the decoder verifies that the connected result and
the discarded arcs account for the entire solver cost, and reports only the
connected result. Proven optima retain the original strict cost check.
