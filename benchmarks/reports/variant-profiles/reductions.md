# Stronger reductions on PACE graphs

The updated solver proved 16 of 17 selected optima within the external
16-second limit, up from 14 at [the threading revision](threads.md) (`dc8f287`).
For the 15 instances where both returned trees, the median speedup was 6.5×
for construction and solving. The sample targets low-treewidth problems
and includes two difficult cases. It cannot predict the full PACE ranking.

## Exact results

Times below include construction, reductions, solving and reconstruction.
The [measurements](reductions.csv) list all 70 observations as 58 rows,
including separate construction times, peak process RSS and whole-worker
wall times. The terminal counts are after construction.

| PACE | Remaining terminals before → after | Previous (ms) | Updated (ms) | Peak MiB before → after |
|---|---:|---:|---:|---:|
| T2/014 | 245 → 95 | 1,620 | 137 | 138 → 88 |
| T2/022 | 221 → 215 | 4,210 | 167 | 364 → 82 |
| T2/026 | 659 → 505 | 6,947 | 544 | 242 → 122 |
| T2/037 | 245 → 219 | 4,761 | 279 | 318 → 83 |
| T2/038 | 212 → 191 | 2,768 | 264 | 137 → 89 |
| T2/197 | 196 → 196 | Timeout | Timeout | — |
| T3/009 | 33 → 32 | Timeout | 2,399 | — → 100 |

T2/022 previously matched the reference with a positive gap. T3/009 previously
timed out. The timed-out runs have no scored solution or RSS measurement.
For those runs the table uses terminal counts from the corresponding
heuristic constructors.

- **Degree-three replacement** uses the two cheapest connections among a
  vertex's neighbours when the global terminal spanning tree is too expensive
  to certify replacement. On T2/014, 532 vertices and 829 edges became 175
  vertices and 263 edges.
- **Separator DP** solves 14 of these instances by eliminating vertices
  and retaining just enough connectivity information on the boundary.
  The few-terminal DP solves another two. On T2/037 the stronger reductions
  cost 43 ms extra in construction. They left a graph narrow enough for
  exact elimination, saving about 4.5 seconds overall.
- **Dual bounds** on T3/009 reduce the 1,730-vertex, 2,647-edge graph to
  756 vertices and 1,099 edges in a private copy during the solve. The
  reduced graph then admits a small enough elimination order. T2/197
  retains 6,096 vertices, exceeding the current 2,048-vertex guard.
- **Process startup** dominated repeated rounds of the long-edge test on
  macOS with automatic worker selection. A separate portable CLI check on
  T3/009 fell from 8.61 to 2.40 seconds after keeping these searches serial.
  These are single observations during testing. The paired matrix already
  pinned reduction jobs to one.

On the three Gurobi comparisons, the updated solver validated availability
and finished by separator DP before constructing a MIP. On T2/037 the
median call fell from 986 to 300 ms, with the same objective of 160,586,161
and a gap of zero, down from 0.0000481.

## Heuristic quality

With `exact=False`, seven of nine trees cost less and two tied. The certified
gap fell on all nine. The heuristic keeps the original model-root ascent
and tries growing regions from up to three high-degree alternative roots.
Five cases ran faster. Four took longer, including T2/037 (217 to 235 ms)
and T3/009 (905 to 964 ms).

| PACE | Objective before → after | Certified gap before → after |
|---|---:|---:|
| T2/014 | 361,557 → 359,114 | 4.06% → 0.09% |
| T2/026 | 8,819,055 → 8,796,465 | 3.62% → 0.27% |
| T2/037 | 164,015,793 → 163,249,635 | 29.79% → 2.59% |
| T2/197 | 122,279 → 122,279 | 62.47% → 11.94% |
| T3/009 | 16,214,245 → 15,906,342 | 3.21% → 0.43% |

## Comparison and reproduction

The [historical same-host SCIP-Jack study](../pace-expanded-local/scip-jack.md)
used SCIP-Jack 2.0 bundled with SCIP 8.0.2 and SoPlex 6.0.2. Comparing
whole workers including imports, input parsing and validation, T2/037
took 5.176 s on the previous SteinerPy revision, 0.675 s here and 0.272 s
in the archive. We did not rerun SCIP-Jack. The wrappers, dates and
thread settings differ.

Inputs come from the [pinned PACE 2018 dataset](https://github.com/PACE-challenge/SteinerTree-PACE-2018-instances/tree/4df73cea9c311faea7d03e6d6bffa8733c34a1aa).
For example, T2/037 is `Track2/instance037.gr`. Each trial ran in a fresh
process on macOS arm64 with Python 3.13.4, NetworkX 3.5, SciPy 1.17.0,
HiGHS 1.12.0, Gurobi 12.0.2 and the optional native extension. The separator
DP itself is pure Python. The public solve allowance was 15 seconds. The
external watchdog also covered startup and preprocessing. Exact and heuristic
rows are single runs with four solver threads. Gurobi rows are medians of
three trials with one solver thread and four separation workers.

Every returned tree passed `benchmarks.pace2018.validate_solution` on the
original graph. This independently checks the tree, terminal coverage and
edge costs. Only a zero solver gap together with reference equality counted
as a proof. To profile one case from a dataset checkout at `../pace2018`,
run the following in each revision.

```sh
export PYTHONHASHSEED=0 STEINERPY_REDUCE_JOBS=1 STEINERPY_ASCENT_JOBS=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export STEINERPY_SEP_THREADS=4
python -m benchmarks.profiling.profile_variants \
    --case ../pace2018/Track2/instance037.gr --threads 4 --repeats 3
```

The profiler repeats calls in one process with a ten-second solve allowance
and requires a proof in exact mode. Compare its median with
`construct_solve_ms`. Use the public API for positive gaps or timeouts.
