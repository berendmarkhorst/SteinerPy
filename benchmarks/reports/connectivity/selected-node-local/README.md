# Selected-node connectivity cuts: local validation

Branch `codex/selected-node-cuts`, based independently on main `626bfd6`.
Implementation: `cea39fe`.

The general selection model can fractionally attach a rewarded cycle through a cheap fractional bridge, even after adding parent witnesses. For a sink-side set S and selected node v in S, the new valid inequality is:

```
sum(selected incoming boundary arcs of S)
  + sum(active roots inside S) >= selected(v)
```

A feasible selected node has a path from an active root. That path either starts inside S or enters S, proving validity. An artificial source with capacity `active(root)` to every possible root separates these inequalities. In undirected models each boundary edge contributes once. All boundary variables are included, including those currently zero. This preserves separately rooted forest components, optional roots, and cyclic edge selections. Original demand/group flows stay in place; these cuts strengthen attachment and do not replace all flow variables.

The adaptive path still first gives the existing MIP a one-second probe. If that times out, it adds parent witnesses, then spends at most one second or one quarter of remaining time on root-LP separation, capped at three rounds/128 cuts, before resuming the MIP. Both HiGHS and Gurobi are supported; the previous incumbent remains the fallback. Graph min-cut calls are cooperative rather than interruptible, so one in-progress call can exceed the separation slice.

On the four-node prize-cycle diagnostic, the canonical minimization LP bound improves from **−2.25 to −2**, matching the integer optimum. In the reported forgone-prize objective this is **0.75 → 1**. Tests also keep an initially zero alternative boundary edge usable after cuts have been generated.

Paired benchmark: 21 case/seed combinations (seven feature families, seeds 42/43/44), two fresh-process MIP repetitions per checkout, one thread, five-second limit, alternating checkout order. There are also 42 separate LP diagnostics. All 20 feasible cases were solved to optimality by both versions in both repetitions; the remaining coverage case was infeasible in both. All paired objectives agree, and all LP bounds were checked against feasible objective values.

| Diagnostic | Baseline LP bound | With cuts |
|---|---:|---:|
| Signed rewards, seed 43 | −21.629630 | −21.527778 |
| Signed rewards, seed 44 | −23.804438 | −23.540023 |

The other 18 feasible LP diagnostics have unchanged bounds. Median candidate/baseline MIP runtime across the 20 feasible case/seed medians is **0.992**: this does not establish a general speedup. Most of these small cases finish before the adaptive strengthening trigger. Resource-tree seed 43 changes from 2.365 to 2.304 seconds, while prize-forest seed 43 changes from 0.584 to 0.659 seconds; that latter case finishes before the trigger, so the timing difference should not be attributed to the new cuts. RSS is broadly unchanged (resource-tree seed 44: 220.9 versus 221.7 MiB). These measurements support targeted relaxation improvement, not a memory reduction or universal runtime claim.

Reproduce with:

```sh
PYTHONDONTWRITEBYTECODE=1 STEINERPY_THREADS=1 python3 benchmarks/benchmark_connectivity.py \
  --source-root /path/to/candidate --compare-root /path/to/main \
  --output /tmp/selected-node-results.json --seeds 42 43 44 --repeats 2 \
  --time-limit 5 --cases resource-tree signed-rewards prize-forest node-budget \
  groups-forest directed-groups coverage-budget --configs flow
```

`results.json.gz` contains the complete observations, environment and probe/model sizes. Candidate LP diagnostics were refreshed after aligning the diagnostic objective for coverage and resetting its final LP time limit; MIP observations were unchanged. The recorded dirty flags reflect measurement before the implementation commit.

Validation: full suite **4,001 passed, 26 skipped, 6 failed**, followed by **38/38 connectivity tests passing** after adding the zero-time MIP/stale-LP regression. The six failures reproduce on unchanged main: the installed NetworkX hypercube/grid generator raises `TypeError: 'bool' object is not iterable`. Tests cover both solvers, directed/undirected selections, forest roots, optional roots, cycles, preserved zero-capacity boundary choices, fallback incumbents and deadlines.

No Snellius runs were attempted. The next experiment should use representative larger instances and compare always-on versus adaptive separation; the local results do not justify replacing the remaining flow formulation yet.
