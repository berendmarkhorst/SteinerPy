# Local reduced-core DP dispatch evaluation

The candidate changes the implicit terminal-count ceiling for the existing exact Dreyfus–Wagner solver from ten to eleven. It uses the current reduced graph and remapped terminal groups, as the dispatcher already did. Explicit environment overrides, compatibility checks and the 50-million-label-entry memory guard remain unchanged. No new reduction rule or DP algorithm is introduced.

The baseline is `99a14a48d1bf883db48d8945c8084425053b6021`; the candidate is `e1d4cf53b009df14af055025711d779ce55f6047`. Both are isolated from the separate long-edge optimization in [PR #121](https://github.com/berendmarkhorst/SteinerPy/pull/121).

## Results

The candidate returned a validated, reference-matching optimum with exact zero gap in **all 24 observations on the twelve newly screened eleven-terminal cores**, and in both observations on prior-known Track3/001. Baseline returned reference-matching certificates in 20 of 24 new-core observations; sixteen set its strict zero-gap proof flag. Baseline did not return a scored certificate on either repeat of Track1/067, Track1/079 or prior-known Track3/001. The evidence supports retaining the modest default increase; all newly admitted cores actually entered DP.

On the already solved Track1/066, median whole-worker time decreased from 6.387 to 0.597 seconds, with median peak RSS 129.6 to 87.3 MiB. On Track1/067 and Track1/079 the candidate obtained exact certificates in 1.364 and 1.243 seconds, respectively; the baseline attempts failed near their budgets, so no successful-solve speedup ratio is claimed. Prior-known Track3/001 changed from two external 30-second timeouts to two exact certificates, median 1.653 seconds and 141.2 MiB.

| Cohort | Observations per arm | Reference-optimal certificates, baseline → candidate | Strict zero-gap proof flags, baseline → candidate |
|---|---:|---:|---:|
| Twelve new 11-terminal cores |24|20 →24|16 →24|
| Prior-known T3/001 |2|0 →2|0 →2|
| Two unchanged 10-terminal controls |4|4 →4|4 →4|
| Two unchanged 12-terminal controls |4|2 →2|0 →0|

These are observation counts, with two repetitions of each case. The four baseline new-core reference matches excluded from its strict proof count are T1/063 and T1/065, whose reported gaps are tiny positive floating-point values (~1e-15 and ~4e-16). T1/069 matches the published optimum in both arms but reports an unknown gap, so neither arm receives a solver-proof flag for it. T1/067 returned an internal no-valid-incumbent RuntimeError in baseline; T1/079 and T3/001 hit the external deadline. T1/080 returned the same internal no-valid-incumbent RuntimeError in both arms. None of those failed observations is scored as a solution.

All seventeen cases retained identical ordered weighted reduced-graph hashes, reduced dimensions, terminal counts and fixed costs across arms/repeats. This isolates the dispatch change. The ten-terminal controls run the same DP path in both arms, and the twelve-terminal controls remain outside DP; their timing variability is not attributed to the change.

The following tables show **medians of two observations** for whole-worker wall time and process peak RSS. Timings on rows with zero accepted certificates are elapsed failed-attempt times. Full peak maxima and phase timings are in [dp-default/summary.json](dp-default/summary.json); proof/reference counts and failure categories are in [dp-default/cohort-summary.json](dp-default/cohort-summary.json).

### Newly screened eleven-terminal cores

| Instance | Reduced nodes | Baseline wall (s) | Default11 wall (s) | Baseline RSS (MiB) | Default11 RSS (MiB) | Accepted certificates | Reference optimum |
|---|---:|---:|---:|---:|---:|---|---:|
| T1/054 | 120 | 0.767 | 0.460 | 91.0 | 79.7 | 2/2 → 2/2 | 1,100,179 |
| T1/057 | 203 | 0.981 | 0.460 | 116.2 | 80.4 | 2/2 → 2/2 | 353 |
| T1/060 | 289 | 1.029 | 0.489 | 96.6 | 81.5 | 2/2 → 2/2 | 467 |
| T1/062 | 377 | 1.631 | 0.489 | 104.1 | 82.5 | 2/2 → 2/2 | 494 |
| T1/063 | 523 | 3.283 | 0.493 | 112.6 | 84.8 | 2/2 → 2/2 | 621 |
| T1/064 | 634 | 3.143 | 0.547 | 118.4 | 85.0 | 2/2 → 2/2 | 506 |
| T1/065 | 671 | 2.468 | 0.542 | 117.6 | 86.0 | 2/2 → 2/2 | 508 |
| T1/066 | 825 | 6.387 | 0.597 | 129.6 | 87.3 | 2/2 → 2/2 | 640 |
| T1/067 | 3668 | 29.346 | 1.364 | 483.4 | 119.5 | 0/2 → 2/2 | 6,673 |
| T1/068 | 77 | 0.656 | 0.436 | 89.8 | 79.0 | 2/2 → 2/2 | 1,200,237 |
| T1/073 | 344 | 1.452 | 0.489 | 101.5 | 82.4 | 2/2 → 2/2 | 386 |
| T1/079 | 3853 | 30.035 | 1.243 | 405.7 | 120.9 | 0/2 → 2/2 | 1,459 |

### Prior-known motivating eleven-terminal core

| Instance | Reduced nodes | Baseline wall (s) | Default11 wall (s) | Baseline RSS (MiB) | Default11 RSS (MiB) | Accepted certificates | Reference optimum |
|---|---:|---:|---:|---:|---:|---|---:|
| T3/001 | 5576 | 30.045 | 1.653 | 492.0 | 141.2 | 0/2 → 2/2 | 2,256 |

### Unchanged ten-terminal controls

| Instance | Reduced nodes | Baseline wall (s) | Default11 wall (s) | Baseline RSS (MiB) | Default11 RSS (MiB) | Accepted certificates | Reference optimum |
|---|---:|---:|---:|---:|---:|---|---:|
| T1/053 | 121 | 0.650 | 0.439 | 78.7 | 78.8 | 2/2 → 2/2 | 1,100,361 |
| T1/058 | 242 | 0.434 | 0.436 | 79.8 | 79.6 | 2/2 → 2/2 | 408 |

### Unchanged twelve-terminal controls

| Instance | Reduced nodes | Baseline wall (s) | Default11 wall (s) | Baseline RSS (MiB) | Default11 RSS (MiB) | Accepted certificates | Reference optimum |
|---|---:|---:|---:|---:|---:|---|---:|
| T1/069 | 64 | 28.472 | 28.588 | 532.3 | 539.6 | 2/2 → 2/2 | 3,271 |
| T1/080 | 3948 | 29.528 | 29.504 | 499.2 | 508.4 | 0/2 → 0/2 | 1,571 |


## Selection before solve performance

The predeclared pool was PACE Track1/053–080 and Track3/002–008: 35 instances, downloaded from dataset commit `4df73cea9c311faea7d03e6d6bffa8733c34a1aa`. The previously motivating Track3/001 was added and explicitly marked `prior_known`; it is not an independent discovery. All 36 preprocessing screens completed within the external 30-second limit. [screen/results.json](screen/results.json) preserves every screening result, including reduced dimensions and block diagnostics; [pool-manifest.json](pool-manifest.json) gives input sources and hashes.

Selection retained every successfully screened reduced eleven-terminal case, plus the smallest and largest reduced-node-count controls at ten and twelve terminals. This gives twelve newly screened eleven-terminal cores, the prior-known Track3/001, and four unchanged controls: seventeen cases. The new eleven-terminal cores range from 77 to 3,853 reduced nodes; Track3/001 has 5,576. The pool intentionally studies the threshold boundary; it is not representative of the entire PACE collection. No screening failure was dropped; there were none. The frozen screen selection file lists the full 36-case pool; its generic `selection_rule` string describes the later DP retention rule, not which cases were screened.

Before any DP matrix observation, the protocol was amended to compare the actual implicit-default candidate directly against baseline, avoiding a duplicate explicit11 pilot followed by another full comparison. The selection and measurement rules were unchanged. [protocol-amendment.md](protocol-amendment.md) records that decision. The older one-case explicit11 experiment on Track3/001 remains exploratory and is not a scored row here.

## Measurement and validation

Each arm ran twice, in alternating order, in fresh worker processes without overlapping solver work. Both arms removed `STEINERPY_DW_MAX_TERMINALS` from the environment, so this tests the actual fallback defaults. Instrumentation records the effective limit and whether DP actually ran. Preprocessing, decomposition and fallback options are otherwise identical; decomposition and dual-ascent fallback are disabled in this matrix.

The external supervisor applies a 30-second whole-worker wall limit and samples process RSS every 50 ms against a 4 GiB guard. Final worker `ru_maxrss` supplements sampled RSS. On macOS this guard is not a hard address-space limit. Wall time includes imports, parsing, preprocessing, solving and original-tree validation. The internal solver allowance is the worker's remaining budget minus two seconds; it can finish with an error before the external deadline if no connectivity-valid incumbent is available. That outcome is recorded separately from an external timeout.

Original solution edges must exist in the original input graph, be unique, form a tree spanning all original terminals, and sum to the reported objective. Returned objectives and lower-bound claims are checked against the pinned published references. Rejected workers contribute no scored certificate or derived lower bound. Full certificates and per-run provenance are retained in [dp-default/results.json](dp-default/results.json).

The inherited validator uses `status="optimal"` when a certificate matches the published optimum even if the solver has not proved it. Proof counts in this report therefore use `solver_proven_optimal` and the recorded gap, separately from `reference_optimal`. A strictly positive floating-point gap, however tiny, does not set that inherited exact-zero flag. This distinction matters for both near-zero-gap baseline cases and the reference-matching but unknown-gap twelve-terminal control.

The host is an Apple M4 with 16 GiB RAM, macOS 26.6.2 arm64, Python 3.13.4, NetworkX 3.5, NumPy 2.4.2, SciPy 1.17.0 and highspy 1.12.0. Threads and Python hash seed were pinned to one and zero respectively; reduction/ascent job counts were one.

## What the reduction and decomposition checks establish

The unchanged reducer already contracts T3/001 from 16 original terminals to 11, with 5,576 nodes, 9,617 edges and fixed cost 25. A separate constructor-only diagnostic confirmed that removing the heavy-round progress threshold and raising its cap to 100 adds a pass but changes neither the canonical graph hash, surviving terminals nor fixed cost. Short-Links and Nearest-Vertex return no contraction seeds. Enabling existing dual-ascent reductions also leaves that graph unchanged. The one-shot constructor times were 0.142 seconds normally, 0.257 with extra rounds and 3.729 with dual-ascent reduction. These are exploratory diagnostics, not paired performance estimates; [reduction-diagnostics.json](reduction-diagnostics.json) and its [script](reduction_diagnostics.py) preserve the evidence. No scheduling change or speculative reduction rule was added.

The screen found only one multi-block core above ten terminals: T1/068. Its three demanded blocks have 4, 2 and 9 terminals (8, 2 and 69 nodes). A separate opt-in `decompose=True` run on the unchanged baseline with an explicit DP ceiling of ten actually invoked DP on those three blocks and validated the original optimum 1,200,237 with zero gap. Whole-worker time was 0.435 seconds; solve time alone was 0.00846 seconds. This single diagnostic, with a 25-second internal allowance and 30-second external limit, establishes an existing modular route; it is not part of the paired matrix and does not justify changing the decomposition default. See [the certificate and route observations](decomposition-probe/result.json) and [the executed script](decomposition_probe.py). Every other screened core above ten terminals was a single demanded block.

The immediate gain here is using the already reduced exact subproblem. Stronger implication/conflict-based reductions remain a separate direction described by [Rehfeldt and Koch, 2023](https://link.springer.com/article/10.1007/s10107-021-01757-5); they were not ported. Structural parameterizations beyond terminal count offer another future direction, rather than a reason to introduce an uncalibrated admission policy. [Jansen and Swennenhuis, ESA 2024](https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.ESA.2024.76).

## Implementation checks and limits

The focused DP suite passed 24 tests. New coverage checks an actual eleven-terminal DP solve with original-edge validation, explicit ten/zero overrides, malformed-environment fallback, the twelve-terminal boundary and both sides of the existing label-memory cap. Existing override-thirteen and compatibility tests also pass. An independent read-only review found no implementation issue.

The existing DP does not enforce `time_limit` internally. Raising its ceiling does not add a hard deadline; an external supervisor is required for a hard end-to-end budget. The local measurements are evidence for this small default adjustment, not a guarantee of runtime on every graph. Further increases should be evaluated separately, particularly given the exponential dependence on terminal count.

## Reproduction

[measure.py](measure.py) and [supervisor.py](supervisor.py) are exact executed copies, with SHA256 values `13b5a514333884c4cb5b638088df5b2d0664e8924cf23427a51ae88cbe86b953` and `f4d32a9bc208f6b241ae53420b4a9256549512119b5dd1fff47c21004cf2db31`. Every row pins the checkout commit, relevant solver-file hashes, wrapper hashes, input hash, official CSV hashes, pool and selection hashes, versions and environment. The candidate was committed before this matrix began.

The input graph files are not included. Fetch them from the URLs in the pool manifest and restore the separately listed Track3/001 input from the same pinned [PACE dataset](https://github.com/PACE-challenge/SteinerTree-PACE-2018-instances/tree/4df73cea9c311faea7d03e6d6bffa8733c34a1aa). The official CSV references are included. For exact-layout replay, restore the checkouts/input directories named near the top of `measure.py`, save `pool-manifest.json` as `POOL/manifest.json`, and run the wrappers together in an empty output directory:

```sh
PYTHONDONTWRITEBYTECODE=1 python3 measure.py screen
PYTHONDONTWRITEBYTECODE=1 python3 measure.py dp-default
```

A relocated replay may adjust path constants and manifest paths before running; retain the frozen files here and report the new hashes. Do not mix existing measured rows with changed identities. The `dp-pilot` option remains in the frozen script but was not run and contributes no published observation.
