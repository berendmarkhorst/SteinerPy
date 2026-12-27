# Expanded local PACE comparison

This is a **predeclared, stratified engineering sample**, not a random sample or
a PACE ranking. Four instances from each official track span small cases,
dense graphs, exact-solver difficulty and memory stress. Track 3/001 deliberately
retains the previously observed incumbent regression. Selection used dimensions
and difficulty in the archived benchmark, before collecting these measurements;
the reasons and exact input/reference hashes are in [`selection.json`](selection.json).

The memory branch preserves all ten paired completed heuristic objectives while
cutting peak RSS by up to 85.6% on this sample. The incumbent branch adds a useful
low-memory success but worsens five other completed cases, so its benefit is a
quality/resource tradeoff. Historical SCIP-Jack proves nine of twelve cases;
baseline exact HiGHS proves five. The cut route is invoked but its LP never
finishes; a separate diagnostic finds a cumulative HiGHS timer-budget problem.
No branches were merged and no solver source was changed.

## Matched protocol

The host is an Apple M4 with 16 GiB physical RAM and ten cores, running macOS
arm64. Every solver, BLAS, reduction and dual-ascent worker is explicitly limited
to **one**. Runs are serial, in fresh processes. Each case/configuration is run
twice; the second repetition reverses branch/solver order. Python hash/random
seeds and SCIP seed-shift/permutation settings are zero. The same pinned inputs,
30-second whole-worker wall limit and 4 GiB sampled RSS guard apply throughout.

The matrix contains 132 observations:

- 12 cases × main/memory/incumbent heuristics × 2 repetitions: 72.
- The same 12 cases × baseline exact HiGHS/SCIP-Jack × 2: 48.
- Track 1/101, Track 2/001 and Track 3/001 × main/cut-branch composed HiGHS × 2: 12.

The wall clock starts before worker launch and includes imports, graph reading,
preprocessing/model construction, solving and original-edge validation. Native
SCIP-Jack receives the remaining allowance less two seconds for validation;
the external supervisor remains authoritative. Tree extraction for composed
outputs is inside the same wall limit, with its elapsed time recorded separately.
An external timeout has no scored returned certificate, even if an unfinished
solver logged an incumbent. Timeouts and memory exits remain in all counts.

The supervisor samples every 50 ms. SteinerPy runs use worker RSS; SCIP-Jack
runs use the concurrent sum of the Python wrapper and its explicitly recorded
native child PID. This avoids silently omitting native memory. Final per-process
`ru_maxrss` values are retained where available; the reported peak is the maximum
of these and sampled concurrent RSS. Peaks of processes at different times are
not summed. This is a sampled guard, **not a hard address-space cap on macOS**;
between-sample peaks can exceed the guard. Memory includes Python parsing and
validation, while native solver and validation-worker peaks are also separate.

The classic configurations reuse `benchmarks.pace2018.worker`, with default
classic preprocessing, constructor dual-ascent acceleration disabled, decomposition
disabled and few-terminal DP threshold ten. The heuristic route still runs its
own dual-ascent heuristic. Exact HiGHS is a baseline context comparison, not a
test of the heuristic-only deadline change. The composed formulation is forced
identically in both branches using the existing harness's composition route.

No solver source files were edited. Worker-only wrappers record actual parent
strengthening, separator invocation, LP calls/completions, added cuts and elapsed
phase work. Checkpoints survive worker termination. Cut counts are totals from
**returned separator calls**; `separator_unfinished_call` explicitly marks an
interrupted call, whose partial cut count/timing must not be interpreted as zero.

## External solver and certificates

The external comparator is the publicly archived **SCIP-Jack 2.0**, built from
the official SCIP Optimization Suite 8.0.2 with SoPlex 6.0.2. It is not the
current request-only SCIP-Jack 2.2, and is not an exact reconstruction of a chart
using SoPlex 5.0. See [`scip-jack.md`](scip-jack.md) and
[`scip-build.json`](scip-build.json) for source/build/version provenance. The binary
and source archive are not redistributed. SCIP uses its own preprocessing and
heuristic/exact search; differing architecture is part of this application-level
comparison, rather than a controlled ablation of one algorithm.

Native original-edge certificates come only from the DIMACS `Finalsolution`
section. They preserve the one-based official vertex IDs. All accepted trees
are checked against original graph edges, costs and terminal connectivity.
SCIP's status and finite bounds establish solver proof status separately from
merely matching a published optimum. Sanitized native stdout and DIMACS logs
are retained with the result artifact so parsed proof/bound fields are auditable.

General composition can return connected graphs with cycles. Those outputs are
checked and retained as **raw connected subgraphs**, with their original objective
and gap. A separate diagnostic extracts an MST using **only returned selected
edges**, verifies its original-edge cost and terminal coverage, and records the
extracted tree certificate/objective. It adds no unselected induced-graph edges
and performs no leaf pruning. An adapted tree gap is computed only from a
finite raw lower bound consistent with the published reference and extracted
feasible objective. Unknown/infinite gaps stay unknown; no proof is invented.

## Measurements

All **132 observations** completed under the declared protocol. Every returned
objective and outcome category repeated identically. Tables show the median of
two whole-worker times and RSS peaks; both individual measurements and complete
edge certificates are in [`results.json.gz`](results.json.gz). These are descriptive
comparisons, not significance estimates. Missing certificates are never scored.

Measured source revisions:

| Label | Branch | Commit |
|---|---|---|
| main | `main` | `626bfd62947d89b91ee5a4be01048d4d5fc5eea4` |
| memory | `codex/heuristic-memory` | `760230c0e6d9199b2542ab504150f3b9b353cb0d` |
| incumbent | `codex/heuristic-incumbent` | `4adaeffa4dea901f66e6f58fd8e7f8b6ff42027e` |
| cuts | `codex/selected-node-cuts` | `66349794c30ad5ccfa166aa9a3b5984e951ae122` |

The incumbent tip includes the earlier report commit; the solver implementation
was unchanged during this batch. The external comparator uses the executable and
library hashes in `scip-build.json`, not the main revision used by its Python checker.

### Heuristic quality and coverage

Main and memory return accepted trees on **10/12 cases** in both repetitions.
Their objectives and reported bounds agree on every common completed case.
Incumbent returns trees on **11/12**: against the ten common cases it improves
one, ties four and worsens five. Only T1/001 is proved optimal by these heuristic
runs. All reference bounds in the selected official manifests coincide with the
published optimum; a reference comparison is distinct from a solver certificate.

| Case | Published optimum | Main = memory objective | Incumbent objective | Incumbent change vs main |
|---|---:|---:|---:|---:|
| T1/001 | 503 | 503 | 503 | +0.00% |
| T1/052 | 25 | 28 | 32 | +14.29% |
| T1/101 | 1,601,190 | 1,601,520 | 1,601,520 | +0.00% |
| T1/197 | 4,292 | 4,531 | 9,146 | +101.85% |
| T2/001 | 1,086 | 1,131 | 1,131 | +0.00% |
| T2/037 | 160,586,161 | 164,015,793 | 166,436,933 | +1.48% |
| T2/014 | 358,989 | RSS guard | 361,557 | New feasible result |
| T2/197 | 111,005 | 122,279 | 137,171 | +12.18% |
| T3/001 | 2,256 | 2,311 | 2,940 | +27.22% |
| T3/009 | 15,841,596 | 16,214,245 | 16,050,775 | -1.01% |
| T3/119 | 689 | 981 | 981 | +0.00% |
| T3/199 | 18,214 | Timeout | Timeout | No returned tree |

The memory change is the best-supported incremental improvement on this sample:
RSS falls **83.6%** on T1/197, **85.6%** on T2/197, **65.8%** on T3/001 and
**65.3%** on T3/009 with the same accepted objective. Runtime savings are smaller
and there is no universal speedup claim.

Incumbent is a real quality/resource tradeoff. T2/014 changes from a >4 GiB
guard failure to a validated tree only **0.72% above optimum**, in 0.88–0.99 s
at about 92 MiB. T3/119 keeps the same objective while approximately halving
runtime and RSS, and T3/009 improves quality. However, the T1/197 objective
more than doubles, T3/001 worsens 27.2%, and T1/052 worsens 14.3% without a
resource gain. These are completed runs with time remaining, not missing
incumbents caused by the outer timeout. The original-graph `n > 2000` guard
skips both Kou and Mehlhorn candidates, while the separate `n * t² > 4,000,000`
guard also suppresses Kou on some smaller graphs. The new cheap candidate can
help, but this portfolio is not a quality-preserving replacement as currently
configured.

| Case | Main seconds / MiB | Memory seconds / MiB | Incumbent seconds / MiB |
|---|---:|---:|---:|
| T1/001 | 0.573 / 74.3 | 0.382 / 73.6 | 0.380 / 77.8 |
| T1/052 | 23.216 / 156.2 | 23.246 / 154.6 | 23.511 / 158.2 |
| T1/101 | 0.467 / 81.3 | 0.469 / 75.2 | 0.497 / 79.8 |
| T1/197 | 12.837 / 828.5 | 12.635 / 135.5 | 10.685 / 118.0 |
| T2/001 | 0.412 / 75.4 | 0.383 / 74.6 | 0.378 / 79.2 |
| T2/037 | 1.972 / 209.7 | 1.914 / 184.8 | 1.092 / 85.8 |
| T2/014 | 22.309 / 4109.4 | 19.505 / 4109.6 | 0.935 / 91.8 |
| T2/197 | 19.586 / 828.0 | 18.228 / 119.0 | 16.125 / 110.7 |
| T3/001 | 4.471 / 308.4 | 4.275 / 105.6 | 4.165 / 99.7 |
| T3/009 | 4.381 / 261.9 | 4.195 / 90.8 | 3.985 / 89.3 |
| T3/119 | 1.679 / 174.1 | 1.651 / 173.1 | 0.768 / 90.6 |
| T3/199 | 30.016 / 151.7 | 30.011 / 152.3 | 30.034 / 155.9 |

T1/001 main times are **0.763 / 0.383 s**, including an initial cold import;
its median must not be interpreted as a stable speed advantage for either branch.
T2/014 guard measurements include work before termination and provide no scored
main/memory tree. T3/199 times out during **preprocessing** for every heuristic
branch, before the modified heuristic routes execute. Constructor preprocessing
is outside those solver-internal deadline changes; the external cap still applies.

### Exact baseline and historical SCIP-Jack

Baseline exact HiGHS returns accepted trees on **6/12 cases**, with proofs on
**5/12**. Historical SCIP-Jack returns trees on **11/12**, proving **9/12**.
Both repeats agree. Counts below are unique cases, not the doubled repetition count.

| Track | HiGHS proved / accepted | SCIP-Jack proved / accepted |
|---|---:|---:|
| 1 (4 cases) | 2 / 2 | 4 / 4 |
| 2 (4 cases) | 3 / 3 | 3 / 4 |
| 3 (4 cases) | 0 / 1 | 2 / 3 |

| Case | HiGHS result | HiGHS seconds / MiB | SCIP-Jack result | SCIP-Jack seconds / MiB |
|---|---|---:|---|---:|
| T1/001 | Proved 503 | 0.387 / 74.2 | Proved 503 | 0.196 / 42.1 |
| T1/052 | Proved 25 | 23.274 / 162.6 | Proved 25 | 0.335 / 72.9 |
| T1/101 | No incumbent | 28.189 / 114.8 | Proved 1,601,190 | 0.219 / 42.0 |
| T1/197 | Timeout | 30.020 / 462.8 | Proved 4,292 | 0.336 / 51.1 |
| T2/001 | Proved 1,086 | 0.599 / 84.0 | Proved 1,086 | 0.217 / 42.0 |
| T2/037 | Proved 160,586,161 | 8.747 / 338.3 | Proved 160,586,161 | 0.272 / 43.1 |
| T2/014 | Proved 358,989 | 3.925 / 149.5 | Proved 358,989 | 0.222 / 45.9 |
| T2/197 | Timeout | 30.046 / 481.2 | Feasible 111,079 | 28.305 / 396.7 |
| T3/001 | Timeout | 30.042 / 490.6 | Proved 2,256 | 0.604 / 47.3 |
| T3/009 | No incumbent | 28.575 / 726.5 | Proved 15,841,596 | 0.252 / 45.0 |
| T3/119 | Feasible 691 | 28.224 / 274.5 | Feasible 694 | 28.329 / 114.0 |
| T3/199 | Timeout | 30.038 / 152.4 | Timeout | 30.015 / 113.2 |

`No incumbent` is the recorded RuntimeError that exact solving stopped before
finding a connectivity-valid feasible incumbent (T1/101 and T3/009). Timeout
rows have no scored returned tree. T3/199 HiGHS timeouts are in preprocessing;
SCIP-Jack also exceeds the outer cap on that case.

SCIP-Jack's T2/197 tree is **0.067% above the reference optimum**, but its
own remaining bound gap is **0.756%**: it is not proved. On T3/119, baseline
HiGHS returns the **better tree, 691 versus 694**, against optimum 689; its
reported bound is unknown. SCIP-Jack's bound gap is 0.829%. Neither proves that
case. Reference equality and solver proof are stored as separate fields.

The native logs attribute seven unique cases to reductions that remove the
graph, two to the dynamic-programming route, two to root-LP time limits with
valid trees, and one to an external timeout. See [`scip-jack.md`](scip-jack.md).
This supports studying specialized reductions and route selection; it does not
isolate LP-backend speed. Both applications include their own preprocessing,
import/startup and certificate handling in the measured wall time.

T2/014 is particularly informative: baseline exact HiGHS proves 358,989 in
3.90–3.95 s at about 150 MiB, while the baseline heuristic portfolio exceeds
4 GiB. Its preprocessing shrinks 3,398 nodes to 532, but shortest-path portfolio
candidates still use the original graph. Heuristic selection and reduced-graph
reuse deserve investigation; exact solving is not invariably the expensive route.

### Composed formulation and cut activation

The same composition wrapper is used on both branches. Raw connected-subgraph
outputs and independently validated selected-edge MST outputs remain separate.
Every returned raw and extracted bound here is **unknown**; extraction supplies
feasibility, not a proof or a fabricated gap.

| Case | Branch | Raw objective → selected-edge MST | Raw structure | Seconds / MiB |
|---|---|---:|---|---:|
| T1/101 | main | 3,301,972 → 2,201,811 | 125 edges / 106 vertices; cyclic | 28.883 / 306.1 |
| T1/101 | cuts | 3,301,972 → 2,201,811 | 125 edges / 106 vertices; cyclic | 28.931 / 314.0 |
| T2/001 | main | 1,089 → 1,089 | 43 edges / 44 vertices; tree | 28.496 / 278.0 |
| T2/001 | cuts | 1,089 → 1,089 | 43 edges / 44 vertices; tree | 28.544 / 273.6 |
| T3/001 | main | No returned certificate | Timeout | 30.059 / 1453.9 |
| T3/001 | cuts | No returned certificate | Timeout | 30.058 / 1459.3 |

MST extraction takes **0.0004–0.0019 s**, included in the whole-worker budget.
It uses only returned selected edges and does not prune terminal-free leaves.
All six cut-branch observations invoke the separator once; every invocation
returns, but **zero LPs finish and zero cuts are added**. Consequently these
measurements establish route activation, not separator efficacy. T3/001 spends
about 13 seconds constructing the existing parent-strengthening constraints
and both branches time out at about 1.4 GiB, without a scored certificate.

A separate post-batch diagnostic identifies a HiGHS timer-budget problem.
After the one-second MIP probe, the same native model already has 1.003864 s
of accumulated runtime; separation sets its absolute native time limit to
0.999910 s. The LP immediately reports `kTimeLimit` after 0.000913 s, with zero
iterations. A fresh copy of the same strengthened LP receives a full second and
performs 10,342 iterations, but **also does not finish**. The fresh model resets
other native state too, so this is not an all-state controlled ablation. The
observed exhausted budget agrees with the [HiGHS 1.12 timer logic](https://github.com/ERGO-Code/HiGHS/blob/v1.12.0/highs/lp_data/Highs.cpp#L3626-L3636).
See [`timer-diagnostic.json`](timer-diagnostic.json) and
[`timer_diagnostic.py`](timer_diagnostic.py). This supplementary diagnostic is
excluded from the 132 matched observations, changes no solver source, and does
not show that giving separation its intended budget would improve outcomes.

### What this evidence covers

The memory comparison exercises removal of heuristic dual-ascent cut history.
It does **not** measure search effects of the exact-path seed-history cap.
The incumbent comparison exercises the classic heuristic portfolio, not exact
warm starts. The composed comparison exposes the local HiGHS activation/budget
limitation; it does not establish benefit on Gurobi or other formulations.
Ordinary PACE instances do **not** exercise prize-collecting whole-subtree pruning.
Baseline exact versus SCIP-Jack is context, not a tuned-backend ablation.

The immediate evidence supports the memory change for the measured heuristic
route. Incumbent needs an explicit quality/resource policy rather than an
unqualified replacement claim; the cut branch needs its LP budget issue resolved
before an efficacy decision. These twelve deliberately selected cases and two
repeats do not justify a universal ranking, a learned policy fit, or claims
about all changed code paths. No solver code was changed or merged by this study.

The compressed artifact embeds all 132 rows, complete returned edge certificates,
environment/source/input hashes, and all 24 native stdout/DIMACS/settings log
bundles (including partial timeout logs). Local paths are sanitized; original and
sanitized log hashes are retained. The executed driver, helper and selection
hashes were checked against the frozen environment before packaging.

## Reproduce

Check out the recorded source revisions separately. Fetch the listed graphs
and `track1.csv`, `track2.csv`, `track3.csv` from the [official dataset](https://github.com/PACE-challenge/SteinerTree-PACE-2018-instances) at revision
`4df73cea9c311faea7d03e6d6bffa8733c34a1aa`. The driver verifies graph hashes and
both the reference-manifest hashes and their objective bounds. Build the
historical SCIP-Jack binary using the recorded build recipe, and install
`psutil` alongside SteinerPy's Python dependencies for the external RSS monitor.

```sh
PYTHONDONTWRITEBYTECODE=1 python3 measure.py --self-check
PYTHONDONTWRITEBYTECODE=1 python3 measure.py \
  --main /path/to/unchanged-main \
  --memory /path/to/heuristic-memory \
  --incumbent /path/to/heuristic-incumbent \
  --cuts /path/to/selected-node-cuts \
  --dataset /path/to/pace2018 \
  --scip-binary /path/to/scipstp \
  --output /path/to/new-results --repeats 2 --time-limit 30 --rss-gb 4
```

After the timed sweep has finished, the separate timer diagnostic can be reproduced
with the cut-branch checkout on `PYTHONPATH`:

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 PYTHONPATH=/path/to/selected-node-cuts \
  python3 timer_diagnostic.py /path/to/pace2018/Track1/instance101.gr \
  /path/to/new-timer-diagnostic.json
```

The output directory retains requests, checkpoints, native logs and all returned
certificates. Restarting resumes only rows with identical run identity. A file
named `PAUSE` in that directory pauses before the next worker; it never pauses
a solver mid-measurement. Do not edit the measured driver, helper, selection,
source checkouts or environment during a run. Two repetitions and selected
engineering cases do not establish universal speedups or replace larger HPC runs.
