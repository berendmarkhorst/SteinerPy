# Prize-collecting subtree-pruning validation

Whole-subtree pruning improves 15 of 34 real PCSPG-JMP heuristic solutions,
with a largest objective reduction of 9.11%; 19 tie and none worsen in this sample.
The observed benefit is solution quality, without an established runtime or memory gain.

This study isolates PR #118 using its matching base `626bfd6` and implementation
`e688a7c`. Main's later memory change is deliberately absent from both snapshots.
No solver source files are edited. The sample contains **all 34 available real
DIMACS PCSPG-JMP instances**, covering the K/P prize regimes and approximately
100, 200 and 400 vertices. This is coverage of one complete benchmark family,
not a random sample of all prize-collecting problems.

## Predeclared protocol

The primary matrix has 34 cases × two revisions × two repetitions = **136 runs**.
The public classic-PC heuristic is invoked with `penalty_cost=0`, `exact=False`,
`preprocess=False`, `pc_reduce=False`, and one solver thread. Ordinary Steiner
preprocessing is forcibly disabled by `PrizeCollectingProblem` itself because
its contractions would discard prizes; explicit False matches that behavior.
The highest-prize vertex supplies the API's single terminal group, as in the
existing PC harness. Original PC validation permits empty and singleton solutions;
it does not require collecting all prize vertices.

A second matrix uses K100, K200, K400, P100, P200 and P400 with the optional
`pc_reduce='pcd+trd'` stack: six cases × two revisions × two repetitions = **24 runs**.
This exercises the shared cleanup inside the PC reduction upper-bound caller.
The public default `exact=True, pc_transform=False` uses the unchanged Big-M flow
model and is outside this focused heuristic/upper-bound comparison.

All 160 runs are serial fresh processes. The second repetition reverses revision
order for each input. A 30-second outer wall clock includes imports, parsing,
construction, solving, instrumentation and certificate checking. Every BLAS,
solver, reduction and dual-ascent worker is explicitly limited to one; Python
hash and random seeds are zero. The supervisor samples worker RSS every 50 ms,
kills its process group above 4 GiB or at the wall deadline, and retains final
`ru_maxrss` for completed workers. This is a sampled RSS guard, not a hard address-
space limit on macOS. Killed runs have no scored returned certificate.

Worker-only wrappers count entered/completed cleanup, upper-bound and new
pruning-kernel calls. They record cleanup input/output objectives, time, kernel
input size and vertex removals. Counters describe completed work at checkpoints;
partial workers are not assumed to have completed unrecorded calls. Removal
counts can count a vertex again across repeated local-search calls and do not
by themselves establish extra benefit over the old leaf-pruning routine.
The kernel-only wrapper introduces small asymmetric overhead; tiny runtime
changes must not be interpreted as clean kernel speedups. No candidate or
solver decision is changed by the wrappers.

## Inputs, certificates and references

Input files are copied from the repository's existing PCSPG-JMP cache and each
SHA-256 matches the archived Snellius campaign. The recorded official source is
[DIMACS PCSPG-JMP](https://dimacs11.zib.de/instances/PCSPG-JMP.zip); its archived
checksum and all per-file hashes are in [`selection.json`](selection.json).
The benchmark independently checks every selected node and original edge,
duplicate/endpoint consistency, connected-tree structure (including legitimate
empty and singleton cases), edge cost, collected/forgone prize and the objective
`edge cost + forgone prize`. Nonnegative costs and prizes are required here.
Reported finite lower bounds must not exceed a checked historical feasible upper.

[`historical-references.json`](historical-references.json) preserves the best
archived feasible certificate for each input; the driver revalidates them before
launching workers. Thirty-one have historical reported exact optima; P400.2,
P400.3 and P400.4 have only checked feasible upper bounds. The old proof labels
are provenance, not newly verified dual certificates. Matching a historical
objective never becomes a new solver proof: `gap == 0` is recorded separately.
A new objective below a historical reported optimum is flagged rather than
silently rejected or relabeled. Historical runtime is not compared with this
local batch.

## Results

All **136 primary runs returned valid original-graph certificates**. Pruning
improved the final objective on **15 of 34 inputs**, tied on 19, and worsened none
in this sample; both repetitions returned identical objectives. The largest
improvement was **P400: 2,948,597 → 2,679,953 (9.11%)**. The previously tested
P400.1 remains tied at 2,910,801, so that single instance understated the benefit.

Eleven pruning results match historical reported optima, versus eight before.
Only K100.4 reports a zero gap in this new heuristic batch (both revisions and
both repetitions); matching an archived objective does not increase that proof
count. No returned objective contradicts a historical reported optimum.

### Primary before/after

Objectives minimize original edge cost plus forgone prizes. Wall time and peak
RSS below are medians of two observations per revision; exact individual times,
gaps, node/edge certificates and counters are in [`results.json.gz`](results.json.gz).
All paired objectives are identical across the two repetitions.

| Instance | Vertices / edges | Objective before → after | Decrease | Wall s before → after | Peak MiB before → after |
|---|---:|---:|---:|---:|---:|
| K100.1.stp | 100 / 348 | 124,108 → 124,108 | 0.00% | 0.387 → 0.535 | 79.41 → 79.45 |
| K100.10.stp | 100 / 319 | 133,567 → 133,567 | 0.00% | 0.418 → 0.420 | 79.42 → 79.37 |
| K100.2.stp | 100 / 339 | 215,036 → 201,816 | 6.15% | 0.419 → 0.420 | 79.37 → 79.39 |
| K100.3.stp | 99 / 407 | 115,953 → 115,953 | 0.00% | 0.419 → 0.449 | 79.39 → 79.74 |
| K100.4.stp | 99 / 364 | 87,498 → 87,498 | 0.00% | 0.584 → 0.532 | 79.49 → 79.42 |
| K100.5.stp | 100 / 358 | 119,078 → 119,078 | 0.00% | 0.383 → 0.415 | 79.38 → 79.38 |
| K100.6.stp | 100 / 307 | 135,201 → 132,886 | 1.71% | 0.383 → 0.388 | 79.32 → 79.46 |
| K100.7.stp | 100 / 315 | 172,457 → 172,457 | 0.00% | 0.388 → 0.405 | 79.34 → 79.43 |
| K100.8.stp | 100 / 343 | 231,547 → 231,547 | 0.00% | 0.409 → 0.414 | 79.37 → 79.51 |
| K100.9.stp | 100 / 333 | 122,917 → 122,917 | 0.00% | 0.432 → 0.436 | 79.57 → 79.31 |
| K100.stp | 100 / 351 | 135,511 → 135,511 | 0.00% | 0.381 → 0.383 | 79.23 → 79.30 |
| K200.stp | 198 / 691 | 348,073 → 329,211 | 5.42% | 0.383 → 0.406 | 81.01 → 80.94 |
| K400.1.stp | 400 / 1470 | 500,916 → 492,424 | 1.70% | 0.440 → 0.442 | 85.98 → 85.92 |
| K400.10.stp | 399 / 1507 | 426,380 → 426,380 | 0.00% | 0.411 → 0.459 | 85.77 → 85.71 |
| K400.2.stp | 400 / 1527 | 479,642 → 479,642 | 0.00% | 0.455 → 0.488 | 87.14 → 87.29 |
| K400.3.stp | 400 / 1492 | 429,454 → 415,328 | 3.29% | 0.462 → 0.487 | 87.45 → 87.46 |
| K400.4.stp | 400 / 1426 | 414,353 → 397,300 | 4.12% | 0.493 → 0.496 | 87.07 → 87.12 |
| K400.5.stp | 400 / 1456 | 554,624 → 554,624 | 0.00% | 0.488 → 0.466 | 86.47 → 86.24 |
| K400.6.stp | 399 / 1576 | 389,297 → 378,236 | 2.84% | 0.518 → 0.487 | 87.79 → 87.71 |
| K400.7.stp | 399 / 1442 | 526,757 → 489,772 | 7.02% | 0.492 → 0.493 | 86.84 → 86.81 |
| K400.8.stp | 398 / 1516 | 424,243 → 419,048 | 1.22% | 0.495 → 0.494 | 86.72 → 86.70 |
| K400.9.stp | 399 / 1500 | 406,281 → 395,796 | 2.58% | 0.485 → 0.441 | 86.02 → 85.90 |
| K400.stp | 400 / 1515 | 384,605 → 356,210 | 7.38% | 0.489 → 0.492 | 87.81 → 87.76 |
| P100.1.stp | 100 / 284 | 1,015,585 → 978,813 | 3.62% | 0.408 → 0.412 | 79.77 → 79.66 |
| P100.2.stp | 100 / 297 | 422,079 → 422,079 | 0.00% | 0.433 → 0.411 | 79.70 → 79.60 |
| P100.3.stp | 100 / 316 | 694,920 → 694,920 | 0.00% | 0.438 → 0.415 | 79.70 → 79.64 |
| P100.4.stp | 100 / 284 | 857,560 → 827,789 | 3.47% | 0.414 → 0.384 | 79.68 → 79.70 |
| P100.stp | 100 / 317 | 814,684 → 814,684 | 0.00% | 0.411 → 0.409 | 79.94 → 79.66 |
| P200.stp | 200 / 587 | 1,395,288 → 1,395,288 | 0.00% | 0.437 → 0.438 | 81.62 → 81.70 |
| P400.1.stp | 400 / 1212 | 2,910,801 → 2,910,801 | 0.00% | 0.548 → 0.548 | 90.16 → 90.13 |
| P400.2.stp | 400 / 1196 | 2,702,912 → 2,638,853 | 2.37% | 0.519 → 0.524 | 89.73 → 89.62 |
| P400.3.stp | 399 / 1175 | 3,063,664 → 3,063,664 | 0.00% | 0.522 → 0.522 | 90.26 → 90.01 |
| P400.4.stp | 399 / 1144 | 2,946,732 → 2,946,732 | 0.00% | 0.518 → 0.523 | 88.59 → 88.32 |
| P400.stp | 398 / 1200 | 2,948,597 → 2,679,953 | 9.11% | 0.520 → 0.493 | 88.88 → 88.89 |

Across 68 primary observations per revision, pooled median whole-worker time was
**0.437 → 0.442 seconds** and median peak RSS was **81.31 → 81.31 MiB**. Wall-time
ranges were 0.379–0.762 and 0.378–0.629 seconds; peak-RSS ranges were 79.17–90.33
and 79.27–90.14 MiB. These short runs include imports, 50 ms supervisor polling
and observation wrappers. Two repetitions and the extra kernel wrapper do not
support a small speedup or slowdown claim. The clear benefit here is better
primal quality, with no established memory saving.

The new kernel actually ran on **all 34 inputs**: 312 completed invocations over
the 68 pruning observations, with removal in 74 calls spanning 29 inputs.
The 3,730 removed-vertex count includes repeated visits across calls, not unique
vertices or extra removals relative to the old algorithm. Both revisions completed
126 shared cleanup calls; every cleanup satisfied the check that its own input
objective was not worsened. These observations establish affected-path coverage,
not a general proof of correctness on arbitrary graphs.

### Optional PC reduction integration

The supplementary matrix remains separate from the primary comparison. Four
inputs completed on both revisions in both repetitions. K400 and P400 timed out
during construction in **all eight associated runs**, with no scored final
certificate. They remain in the table; their objectives and pruning efficacy are
unknown within this cap. All 16 completed supplementary certificates validate.

Times show repetition 1 / repetition 2, including both 30-second cutoffs. RSS is
the two-run median; killed runs have sampled RSS only.

| Input | Objective before → after | Before wall s (r1 / r2) | After wall s (r1 / r2) | Peak MiB before → after |
|---|---:|---:|---:|---:|
| K100.stp | 135,511 → 135,511 | 1.085 / 1.086 | 1.081 / 1.089 | 81.20 → 81.96 |
| K200.stp | 348,073 → 329,211 | 6.450 / 6.396 | 6.448 / 6.446 | 90.28 → 90.43 |
| K400.stp | timeout → timeout | 30.049 / 30.036 | 30.023 / 30.034 | 100.33 → 100.26 |
| P100.stp | 814,684 → 814,684 | 0.861 / 0.755 | 0.756 / 0.766 | 81.30 → 80.94 |
| P200.stp | 1,369,325 → 1,369,325 | 4.668 / 4.666 | 4.668 / 4.685 | 85.21 → 85.20 |
| P400.stp | timeout → timeout | 30.054 / 30.040 | 30.042 / 30.024 | 93.04 → 94.23 |

The reduction upper-bound caller completed eight times per revision on the four
finished inputs. Its shared cleanup was observed during construction for K200,
P100 and P200; K100's upper-bound path returned without invoking that cleanup.
The new bound is tighter on those three inputs:

| Input | Constructor feasible upper before → after | Final objective before → after |
|---|---:|---:|
| K200 | 348,073 → 329,211 | 348,073 → 329,211 |
| P100 | 899,565 → 835,010 | 814,684 → 814,684 |
| P200 | 1,532,251 → 1,407,046 | 1,369,325 → 1,369,325 |

Both repetitions agree on these bounds and objectives. Edge-removal counts were
unchanged between revisions on all four completed reduction inputs. A tighter
intermediate bound therefore does not automatically improve the final candidate
or reduce runtime. The optional reduction stack costs about 0.8–6.5 seconds on
the completed cases and exceeds 30 seconds on the two 400-vertex cases in both
revisions; this expense is distinct from the fast primary heuristic route.

The last saved counters for killed constructors are partial phase checkpoints.
They may show an entered cleanup/kernel with no recorded completion even if
later work occurred before termination. They cannot identify which operation
consumed the remaining constructor time or prove that the first cleanup stalled.

### Scope and remaining uncertainty

This matched experiment supports the quality benefit of #118 on classic PC
heuristics and confirms its use in the optional PC reduction upper bound. It
covers one real benchmark family up to 400 vertices, not large-scale PCST,
directed/constrained/composed variants, ordinary Steiner instances, or the public
default exact Big-M path. The default exact path does not use this cleanup.
No claim about exact search speed or Snellius memory follows from these runs.

The comparison is strictly old base `626bfd6` versus `e688a7c`; it does not mix in
the later memory changes on main. The separate integration check below is
additional compatibility evidence, not part of these measurements.
All 160 planned observations are retained: 152 valid certificates and eight
outer timeouts, with no rejected certificate, worker error or memory-guard kill.


## Separate integration compatibility check

After the matched batch finished, an independent reviewer tested an isolated
snapshot of newer main `99a14a48d1bf883db48d8945c8084425053b6021` with only the
`626bfd6` → `e688a7c` pruning source/test patch applied. **577 tests passed in
3.80 seconds, with zero failures or skips**. No branch was merged by this check,
and it adds no observations to the 160-row timing matrix.

The focused test files were:

- `tests/test_pc_strong_pruning.py`
- `tests/test_pc_transform.py`
- `tests/test_pc_reductions.py`
- `tests/test_directed_pc.py`
- `tests/test_nonnegative_costs.py`
- `tests/test_mwcsb.py`

The integration snapshot retained main's three heuristic `cut_limit=0` callers
and its 100,000-membership default history cap. The executed source/test hashes
were unchanged after the test run; nine key file hashes were independently
rechecked against the snapshot. This verifies compatibility with the merged
memory work within the focused tests, without a new performance measurement.

[`integration-test-result.json`](integration-test-result.json) records the exact
command, commit and patch hashes, source/test hashes and exit/result evidence.
The retained stdout evidence is the completion excerpt `577 passed in 3.80s`;
the full progress stream was not separately saved.

## Reproduce

The measurements used an Apple M4 with 16 GiB RAM and macOS 26.6.2 arm64,
global Python 3.13.4, NetworkX 3.5, NumPy 2.4.2, SciPy 1.17.0, HiGHS 1.12.0
and psutil 7.0.0. The source and driver hashes are preserved in the compressed
results, together with every row and full selected-node/edge certificate.
The executed driver SHA-256 is
`0858e1dce6ef9dbc08aed16f0e4ebf56526343607c2eb219ee63b1d1b2b3b6f1`.

Use global Python 3.13 with NetworkX, NumPy, SciPy, highspy and psutil, or the
recorded versions in the result metadata. Supply separate checkouts or `git
archive` snapshots of the pinned baseline/pruning commits containing `steinerpy/`
and `benchmarks/stp_parser.py`. The driver verifies hashes of all those modules,
so a subsequently merged main checkout cannot silently replace the baseline.
Fetch the 34 files from the recorded archive and keep their original filenames.

```sh
PYTHONDONTWRITEBYTECODE=1 python3 measure.py --self-check
PYTHONDONTWRITEBYTECODE=1 python3 measure.py \
  --baseline /path/to/626bfd6 --pruning /path/to/e688a7c \
  --dataset /path/to/PCSPG-JMP --output /path/to/fresh-results
```

A `PAUSE` file in the output directory pauses between workers; no solver is paused
mid-measurement. Resuming requires identical input/source/driver/environment
identity. The output retains every request, checkpoint and returned certificate.
Only report/measurement artifacts are created; no solver code is merged here.
