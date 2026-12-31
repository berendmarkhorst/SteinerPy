# Threading and the gap to SCIP-Jack

The optional native build proved all 12 selected PACE optima in this study.
The [previous branch revision](large.md) (`6db202a`) proved nine, matched one
reference without a proof and found no valid incumbent on two. The sample
targets few-terminal and cut-separation bottlenecks. Only seven instances
overlap the historical SCIP-Jack study. These counts do not estimate PACE
performance overall.

## What saved time

Times are milliseconds for problem construction and solving. The [data](threads.csv)
also separate those phases, peak process RSS and whole-worker time. A dash
means the configuration was not timed. Times for unsuccessful searches are
in the CSV.

| PACE | Previous, 1 thread | Portable, 1 thread | Native, 1 thread | Native, 4 threads | Native, 8 threads |
|---|---:|---:|---:|---:|---:|
| T1/052 | 17,963 | 676 | 547 | 448 | 448 |
| T1/066 | 162 | 161 | 56 | 38 | — |
| T1/067 | 867 | 740 | 459 | 169 | 130 |
| T1/069 | Unproved | — | 16 | 14 | — |
| T1/079 | 790 | 741 | 297 | 124 | 103 |
| T1/080 | No incumbent | 1,440¹ | 606 | 221 | 173 |
| T1/101 | No incumbent | — | 1,085 | 380 | 376 |
| T3/001 | 1,110 | 1,029 | 493 | 199 | 167 |

¹ This one portable run explicitly set `STEINERPY_DW_MAX_TERMINALS=12`.
The portable default remains 11.

- **Preprocessing.** T1/052 spent 17.73 seconds in preprocessing alone.
  Stopping expensive tests when a large input already fits the exact dynamic
  program (DP) saved most of the time. This also helps the portable build.
  The constructor runs before the choice of solve mode, so a larger remaining
  graph can affect heuristic quality and memory. Set `dp_aware=False` to
  retain full reductions.
- **Threading.** Repeating SciPy Dijkstra searches in Python thread pools
  barely changed elapsed time on the four pilot graphs. For example, 750
  searches on T3/001 took 296 ms with one worker and 303 ms with four
  (SciPy 1.17). Native DP instead shares one label table, with a private
  Dijkstra heap per worker. T3/001 fell from 493 to 199 ms going from one
  to four native threads. Peak RSS changed from 135.6 to 135.8 MiB.
- **Dispatch.** A 12-terminal core of 3,948 nodes (T1/080) and a 16-terminal
  core of 301 nodes (T1/101) fit the native work and memory limits. T1/080
  fell from 495 MiB without an incumbent to 149 MiB with a proof. T1/101
  used more memory for the proof, 155 MiB versus 118 MiB. The native limit
  uses an estimate of merge work, not a time guarantee.
- **Cut separation.** On T2/037 with Gurobi pinned to one solver thread,
  the previous separator took 3,624 ms for the whole call. The native
  separator took 1,302 ms with one worker and 992 ms with four. All three
  returned the reference 160,586,161 with gap 0.0000481. We count this as
  feasible. HiGHS returned a zero gap in 4,665 ms with four threads.
- **Heuristics.** All eight paired `exact=False` cases preserved objectives
  and gaps. Sparse terminal boundaries let Kou reconstruct only selected
  paths for eligible integer costs. On SteinLib d15 the isolated Kou step
  fell from 187 to 18 ms (three timed trials). On PACE T2/014, a separate
  portable run used 100 MiB and returned 361,557 in 414 ms, 0.72% above
  optimum. Its certified gap was 4.06%. On T1/052 the faster heuristic
  used 175 MiB versus 160 MiB previously.

## Historical comparison

These are **whole-worker seconds**, including imports, input reading and
validation. The last column comes from the [archived same-host comparison](../pace-expanded-local/README.md)
of SCIP-Jack 2.0 bundled with SCIP 8.0.2 and SoPlex 6.0.2. It ran with one
thread. We did not rerun SCIP-Jack. The scripts, dates and worker counts
differ. The table shows where to focus the next comparison.

| PACE | Previous | Native 1 thread | Native 4 threads | Historical SCIP-Jack |
|---|---:|---:|---:|---:|
| T1/001 | 0.389 | 0.379 | — | 0.196 |
| T1/052 | 18.438 | 1.013 | 0.905 | 0.335 |
| T1/101 | No incumbent | 1.463 | 0.766 | 0.219 |
| T2/001 | 0.615 | 0.502 | — | 0.217 |
| T2/014 | 3.234 | — | 2.031 | 0.222 |
| T2/037 | 7.515 | — | 5.049 | 0.272 |
| T3/001 | 1.515 | 0.880 | 0.583 | 0.604 |

T3/001 is close in elapsed time, with higher memory use and more threads.
The largest remaining gap is on Track 2. On T2/037, SteinerPy retained
681 nodes and 245 terminals. Enabling dual-ascent reductions fixed no
additional variables in a pilot. [SCIP-Jack reduced the graph](../pace-expanded-local/scip-jack.md)
to 32 nodes and 17 terminals before solving it by DP. Reducing the number
of remaining terminals is the next target on these sparse graphs.

## Reproduction

The study used macOS arm64, ten cores, Python 3.13.4, NetworkX 3.5,
SciPy 1.17.0, NumPy 2.4.2, HiGHS 1.12.0 and Gurobi 12.0.2.
Input SHA256 values match the [PACE selection](../pace-expanded-local/selection.json)
and [DP screening set](../dp-core-local/screen/results.json) from dataset
commit `4df73cea9c311faea7d03e6d6bffa8733c34a1aa`. Each observation used a
fresh process, a 29-second solver allowance and a 30-second external limit.
Each returned tree passed `benchmarks.pace2018.validate_solution` on the
original graph. Only zero gaps count as proofs. Peak RSS includes imports
and validation. Entries are medians, with one to three observations per
configuration. Only the isolated rerun of the T1/069 baseline is included.
Its first run overlapped the test suite.

For a local check, use a checkout of the pinned dataset at `../pace2018`.
The profiler below repeats solves in one process, excluding input parsing
and validation, so compare its median with `construct_solve_ms`. Use a clean
environment without the optional extension for the portable measurements.

```sh
export PYTHONHASHSEED=0 STEINERPY_REDUCE_JOBS=1 STEINERPY_ASCENT_JOBS=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
casefile=../pace2018/Track3/instance001.gr
python -m benchmarks.profiling.profile_variants --case "$casefile" --threads 1
python -m pip install ./native
for workers in 1 4 8; do
  python -m benchmarks.profiling.profile_variants --case "$casefile" --threads "$workers"
done
```

In the CSV, `exact` requests HiGHS, `heuristic` requests `exact=False`, and
`gurobi` keeps the backend on one thread while varying
`STEINERPY_SEP_THREADS`. An empty DP terminal count means DP did not run.
The profiler requires a zero gap for exact trials, so use the public API
directly for interrupted or positive-gap cases.
