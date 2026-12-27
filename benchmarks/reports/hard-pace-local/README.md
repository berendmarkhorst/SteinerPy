# Before/after on hard PACE instances, locally

Measured 2026-12-27 on macOS arm64, Python 3.13.4, NetworkX 3.5,
NumPy 2.4.2, SciPy 1.17.0 and HiGHS 1.12.0. These are matched local runs,
not timings compared across the laptop and Snellius. Source revisions are
recorded per result in `results.json.gz`; `main` was not merged or modified.

## Protocol and inputs

Each configuration runs twice, in a fresh Python process, serially. The second
repetition reverses branch order. The 30-second wall limit starts before process
launch and includes Python imports, parsing, preprocessing, model construction,
solving and validation. Solver, BLAS, reduction and dual-ascent workers are all
explicitly limited to one; Python hash seed and random seed are zero. The
few-terminal DP threshold is ten, matching the existing PACE harness.

The supervisor samples **worker RSS** every 50 ms, killing its process group if
sampled RSS exceeds 4 GiB or wall time expires. This is a sampled guard, not a
hard address-space limit on macOS; a between-sample peak can exceed it. Completed
workers also report `ru_maxrss`; the reported peak is the larger of that value
and sampled RSS. Timed-out workers have sampled RSS only. These configurations
do not start subprocess pools because both `STEINERPY_REDUCE_JOBS` and
`STEINERPY_ASCENT_JOBS` are one.

The official PACE files and reference CSVs come from
[the organizers' pinned dataset revision](https://github.com/PACE-challenge/SteinerTree-PACE-2018-instances/tree/4df73cea9c311faea7d03e6d6bffa8733c34a1aa).
The driver checks input hashes against the repository's archived PACE results.

| Input | Nodes / edges / terminals | Reference optimum | SHA-256 |
|---|---:|---:|---|
| PACE Track 3 `instance001.gr` | 6,405 / 10,454 / 16 | 2,256 | `57b06e0686347939436566441bedf41e22dd0abee6d48145243ccbe92d2f7fae` |
| PACE Track 1 `instance101.gr` | 311 / 579 / 16 | 1,601,190 | `f3b57ceb37a9840155986ce81c3b6d1d056749dc68258a17ea0cfd50b3ca0c5c` |
| PCSPG-JMP `P400.1.stp` (supplementary, **not PACE**) | 400 / 1,212 / 120 prize nodes | 2,808,440 | `46eeff2f1905887dd1b81f9b7414a9369c1c106a4aa0571e61fdc49f949c224a` |

Reference-manifest SHA-256 values are
`39f91cc4f7fc8fc3e807a0a483983187a420384ed6031827c28ff4df97c07632`
for `track3.csv` and
`a528be515e4d77abf3ef968989f619a62ab5eddc61f099a874c6f8527c39fdaa`
for `track1.csv`; both were fetched from the same pinned revision.

The PC reference is the checked Gurobi proof in the repository's archived
`v1.1.0-snellius-20261028/pcstp/results.csv.gz`, not an independently published
PACE optimum. Track 3/001 is a genuine exact-solver stress case: the archived
v1.1.0 HiGHS run timed out at 1,800 seconds. Track 1/101 likewise failed to return
a valid exact HiGHS incumbent in the earlier full sweep. Those historical
observations justify case selection; their runtime is not used as a baseline.

`heuristic` and `highs` reuse `benchmarks.pace2018.worker`, with classic
preprocessing enabled, `dual_ascent=False` constructor acceleration, and
decomposition disabled. Heuristic mode still runs its own dual-ascent heuristic.
`composition-highs` forces the same composed formulation in both checkouts using
the existing harness's `composition_problem`, rather than comparing it against
the specialized classic formulation. The PC comparison runs classic
`PrizeCollectingProblem(..., penalty_cost=0, pc_reduce=False, preprocess=False)`
with `exact=False`; plain PACE does not invoke the new PC pruning.

Returned PACE solutions are independently checked for valid original edges,
tree connectivity, terminal coverage and recomputed objective. All returned
gaps must be finite and nonnegative; reconstructed heuristic lower bounds must
not exceed the reference optimum. PC certificates additionally record selected
nodes and recompute edge costs plus prizes of unselected nodes. A timeout has
**no scored incumbent**, even if an internal solver may have found one.

## Results

Each objective below was identical in the two repetitions. Wall and RSS values
are medians unless both individual timings are shown. Raw certificates, status,
proof/reference distinctions, phase timings and memory remain in
[`results.json.gz`](results.json.gz).

| Source | Measured revision | Relationship |
|---|---|---|
| `main` | `626bfd6` | Baseline |
| `codex/heuristic-memory` | `760230c` | Based on main |
| `codex/heuristic-incumbent` | `543a79b` | Includes the memory branch |
| `codex/selected-node-cuts` | `6634979` | Based independently on main |
| `codex/pc-strong-pruning` | `e688a7c` | Based independently on main |

### Track 3/001: heuristic

| Source | Accepted trees | Objective | Gap to known optimum | Reported certified gap | Wall s | Peak RSS MiB |
|---|---:|---:|---:|---:|---:|---:|
| main | 2/2 | 2,311 | 2.44% | 14.50% | 4.349 | 306.47 |
| memory | 2/2 | 2,311 | 2.44% | 14.50% | 4.246 | 104.12 |
| incumbent | 2/2 | 2,940 | 30.32% | 32.79% | 4.070 | 98.52 |

The memory change reduces peak RSS by **66.0%** on this instance with unchanged
objective and bound. The small runtime difference is not a robust speedup
claim from two repetitions.

**Do not merge the incumbent branch in its current form.** Its objective is
**27.2% worse** than main and the memory-only branch despite returning well
before the 30-second budget. The graph-size guard skips both Kou and Mehlhorn
candidates when the original graph exceeds 2,000 nodes (this input has 6,405;
its reduced graph has 5,576). The current static guard trades away solution
quality even when substantial time remains. It saves only another **5.60 MiB**
over the memory-only change here. Both solutions retain the same lower bound,
1,976; the larger certified gap reflects the worse incumbent, not a stronger
proof. These measurements do not identify which skipped candidate supplied
the baseline's final tree.

### Track 3/001: exact-path control

| Source | Accepted trees | Outcome | Wall s | Sampled peak RSS MiB |
|---|---:|---|---:|---:|
| main | 0/2 | Both reached wall limit | 30.033 | 495.16 |
| incumbent | 0/2 | Both reached wall limit | 30.010 | 488.58 |

Neither run returned a checked incumbent before termination. The constructor
has dual-ascent acceleration disabled, and the changed heuristic-only deadline
path is not used by this exact configuration. This is a control with a negative
result, not evidence of an exact warm-start or proof-speed improvement. Timing
and memory differences at the timeout are not grounds for a speedup claim.

### Track 1/101: composed formulation

| Source | Accepted PACE trees | Outcome | Wall s | Peak RSS MiB |
|---|---:|---|---:|---:|
| main | 0/2 | Returned cyclic connected subgraph | 28.621 | 312.24 |
| selected-node cuts | 0/2 | Returned cyclic connected subgraph | 28.603 | 312.83 |

All four outputs contain 125 original edges on 106 vertices, form one connected
component, and cover every terminal. Their recomputed raw objective is
3,301,972; they contain cycles and have no finite reported gap. The existing
PACE harness requires a tree and rejects them with
`ValueError: solution is not a tree spanning all terminals`. General feature
composition allows connected subgraphs, so this is a mismatch with the strict
PACE tree-output protocol, not a claim that the returned graph is disconnected.
The outputs remain **unscored** here; no retrospective MST repair was applied.
The raw edge certificates and post-timing structural checks are retained.

There is no observed improvement from the cut branch on this case. This run
uses the affected composition route, but the existing PACE worker does not
record separator activation or cut counts; it cannot establish which cuts were
added. The branch's separate small-instance LP/correctness evidence remains
in its existing selected-node-cut report.

### Supplementary PCSPG-JMP P400.1: whole-subtree pruning

| Source | Accepted trees | Objective | Gap to archived optimum | Certified gap | Individual wall s | Median peak RSS MiB |
|---|---:|---:|---:|---:|---|---:|
| main | 2/2 | 2,910,801 | 3.64% | 65.24% | 2.099, 0.490 | 85.43 |
| strong pruning | 2/2 | 2,910,801 | 3.64% | 65.24% | 0.539, 0.543 | 90.50 |

Both versions return the same objective and bound on this real PC instance.
The first baseline call is substantially slower than its repeat, so these
timings do not support a reliable speedup conclusion. The pruning change adds
about 5.07 MiB peak RSS here. Its earlier exhaustive small-forest correctness
tests and synthetic objective improvements are separate evidence; this case
does not demonstrate an additional solution-quality gain.

## Reproduction

Check out the five recorded revisions separately, fetch the two official graphs
and their `track1.csv`/`track3.csv` manifests into a dataset directory, and use
the existing `benchmarks/data/PCSPG-JMP/P400.1.stp` input. Install `psutil` for the
external RSS monitor in addition to the package's usual dependencies. No
Gurobi installation or license is required.

```sh
PYTHONDONTWRITEBYTECODE=1 python3 measure.py \
  --main /path/to/unchanged-main \
  --memory /path/to/heuristic-memory \
  --incumbent /path/to/heuristic-incumbent \
  --cuts /path/to/selected-node-cuts \
  --pruning /path/to/pc-strong-pruning \
  --dataset /path/to/pace2018 \
  --pc-input /path/to/PCSPG-JMP/P400.1.stp \
  --output /path/to/new-results --repeats 2 --time-limit 30 --rss-gb 4
```

The output directory must be fresh. It retains local request/progress JSON,
worker logs, environment metadata and complete result certificates. The
published compressed artifact removes absolute local paths only. An initial
pilot omitted the reduction-pool pin; it was discarded and is not included in
any reported measurement.

This is a small engineering check, not a representative PACE ranking or a
statistically established speedup. Two repetitions and these selected cases
cannot establish general performance, nor replace Snellius-scale testing.
