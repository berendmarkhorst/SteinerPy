# SteinerPy performance against main

Compared `perf/profile-solver-variants` (`263f730`) with GitHub `main` (`f2476f5`) on 1 January 2027. [Paired measurements and solution quality](main-comparison.csv).

The 13 public variants took 447 ms on main and 292 ms on the branch in total for one exact solve each, using the median time per case. The largest absolute savings were on group, directed group, node-weighted and directed problems. Full-terminal rose from 2.55 to 2.85 ms. Peak process memory stayed within 1.1 MiB of main for every one of these exact solves.

Across the 25 standard cases, the sum of median times fell 39% in exact mode (6.25 to 3.84 s) and 59% in feasible mode (2.25 to 0.92 s). Median paired peak memory changes were 0.00 and +0.02 MiB respectively. Large cases dominate these time totals.

All 26 exact pairs matched objectives with zero gap. SteinLib d20 showed the largest memory saving, from 1,045 to 134 MiB at cost 537. Its end-to-end time includes work outside the solver time limit.

In feasible mode, SteinLib d15 improved from 1,123 to the [known optimum](../../optima.py) of 1,116. The 2,000-node tree retained cost 1,139 while its reported gap fell from 44.16% to 0.26%. All other feasible pairs matched objectives and reported gaps. The three 8,000-node directed cases still had gaps of 79–85%. The directed prize case used 5.75 MiB more memory despite running 18.46× faster.

## How to read the tables

Each arrow runs from main to the branch. Speedup is main time divided by branch time. Times include problem construction, preprocessing, solving and reconstruction. Peak resident memory includes Python, imports and input generation through the first solve. Sub-millisecond differences and small memory changes can reflect run-to-run noise.

The first 13 rows in each mode cover the public variants on a fixed 24-node graph or 10 rectilinear points. The next eight cover constraints and combinations. The final four standard cases use 1,001-node stars and 400-node graphs with 11 terminals or 199 directed targets. Larger supplemental cases follow. Each row represents one input, so the results do not predict performance on every graph.

## Exact

| Case | Nodes | Time (ms) | Speedup | Peak RSS (MiB) |
|---|---:|---:|---:|---:|
| steiner | 24 | 1.24 → 1.14 | 1.09× | 77.8 → 77.9 |
| directed | 24 | 39.55 → 19.06 | 2.07× | 85.6 → 86.6 |
| group | 24 | 85.44 → 56.79 | 1.50× | 84.5 → 83.9 |
| directed_group | 24 | 59.79 → 37.37 | 1.60× | 84.1 → 84.0 |
| partial_terminal | 24 | 2.58 → 1.87 | 1.38× | 79.0 → 78.0 |
| full_terminal | 24 | 2.55 → 2.85 | 0.90× | 78.2 → 78.4 |
| hop_constrained | 24 | 33.20 → 16.57 | 2.00× | 82.0 → 81.9 |
| prize_collecting | 24 | 35.45 → 28.35 | 1.25× | 84.2 → 84.3 |
| directed_prize_collecting | 24 | 22.63 → 14.16 | 1.60× | 82.5 → 82.7 |
| node_weighted | 24 | 67.32 → 34.41 | 1.96× | 84.0 → 83.7 |
| max_weight_connected | 24 | 38.90 → 29.50 | 1.32× | 84.5 → 84.3 |
| budgeted_max_weight_connected | 24 | 36.55 → 30.42 | 1.20× | 85.0 → 85.4 |
| rectilinear | 10 points | 21.93 → 19.59 | 1.12× | 79.3 → 79.2 |
| forest | 24 | 109.32 → 89.81 | 1.22× | 86.7 → 86.4 |
| degree | 24 | 38.99 → 21.39 | 1.82× | 82.2 → 82.2 |
| budget | 24 | 354.80 → 348.17 | 1.02× | 108.2 → 108.4 |
| pc-transform | 24 | 31.14 → 21.68 | 1.44× | 81.9 → 82.0 |
| groups | 24 | 62.41 → 34.92 | 1.79× | 83.6 → 83.6 |
| prize-forest | 24 | 150.34 → 149.26 | 1.01× | 93.0 → 93.5 |
| coverage-feasible | 24 | 37.49 → 36.58 | 1.02× | 84.7 → 84.8 |
| signed-rewards | 24 | 78.29 → 78.07 | 1.00× | 86.7 → 86.8 |
| large-budget | 1001 | 518.34 → 257.72 | 2.01× | 105.8 → 106.0 |
| large-node | 1001 | 1,142.45 → 183.36 | 6.23× | 113.6 → 111.9 |
| few-terminals | 400 | 113.13 → 96.55 | 1.17× | 83.7 → 83.6 |
| many-terminals | 400 | 3,167.08 → 2,233.26 | 1.42× | 155.4 → 145.5 |
| d20 | 1000 | 11,288.27 → 491.05 | 22.99× | 1045.2 → 133.5 |

## First feasible or heuristic

| Case | Nodes | Time (ms) | Speedup | Peak RSS (MiB) |
|---|---:|---:|---:|---:|
| steiner | 24 | 1.34 → 1.16 | 1.15× | 78.0 → 78.0 |
| directed | 24 | 0.44 → 0.48 | 0.92× | 78.4 → 78.4 |
| group | 24 | 90.01 → 58.91 | 1.53× | 84.5 → 84.6 |
| directed_group | 24 | 0.67 → 0.65 | 1.02× | 78.5 → 78.5 |
| partial_terminal | 24 | 37.39 → 36.43 | 1.03× | 85.8 → 85.8 |
| full_terminal | 24 | 58.82 → 57.92 | 1.02× | 87.3 → 87.3 |
| hop_constrained | 24 | 34.49 → 17.21 | 2.00× | 81.9 → 82.2 |
| prize_collecting | 24 | 36.58 → 29.75 | 1.23× | 84.6 → 84.4 |
| directed_prize_collecting | 24 | 0.63 → 0.65 | 0.97× | 78.5 → 78.6 |
| node_weighted | 24 | 62.79 → 36.19 | 1.74× | 83.6 → 83.7 |
| max_weight_connected | 24 | 1.61 → 1.23 | 1.31× | 78.6 → 78.6 |
| budgeted_max_weight_connected | 24 | 37.89 → 31.75 | 1.19× | 85.2 → 85.5 |
| rectilinear | 10 points | 14.18 → 12.39 | 1.14× | 79.1 → 80.7 |
| forest | 24 | 1.70 → 1.40 | 1.21× | 78.5 → 78.5 |
| degree | 24 | 41.48 → 21.86 | 1.90× | 82.1 → 82.2 |
| budget | 24 | 31.50 → 25.39 | 1.24× | 87.7 → 87.7 |
| pc-transform | 24 | 1.56 → 1.35 | 1.16× | 78.6 → 78.7 |
| groups | 24 | 65.15 → 37.14 | 1.75× | 83.5 → 83.6 |
| prize-forest | 24 | 39.36 → 39.72 | 0.99× | 84.5 → 84.5 |
| coverage-feasible | 24 | 21.01 → 20.55 | 1.02× | 83.6 → 83.8 |
| signed-rewards | 24 | 25.03 → 25.25 | 0.99× | 83.3 → 83.4 |
| large-budget | 1001 | 479.45 → 264.57 | 1.81× | 106.0 → 105.8 |
| large-node | 1001 | 1,136.05 → 183.59 | 6.19× | 113.7 → 112.1 |
| few-terminals | 400 | 16.55 → 5.97 | 2.77× | 80.5 → 80.3 |
| many-terminals | 400 | 12.42 → 5.39 | 2.30× | 81.4 → 81.1 |
| large-tree | 2000 | 998.67 → 71.69 | 13.93× | 103.4 → 91.1 |
| large-group | 8000 | 2,837.18 → 272.06 | 10.43× | 174.9 → 167.4 |
| large-prizes | 8000 | 4,518.06 → 244.75 | 18.46× | 157.8 → 163.6 |
| many-terminals | 8000 | 2,521.09 → 123.26 | 20.45× | 133.0 → 124.9 |
| d15 | 1000 | 1,989.60 → 150.14 | 13.25× | 159.9 → 89.4 |

## Method

The [profiling harness](../../profiling/profile_variants.py) ran serially in a fresh process for each revision, case and mode, alternating revision order. Each process did one untimed solve followed by five timed solves for standard cases, three for supplemental feasible cases and one for SteinLib d20. Treat d20 as a single observation. The solver limit was 10 seconds. Blank gaps in the CSV indicate nonfinite gaps. Blank costs mean the solution did not report a separate total cost.

The host ran macOS 26.6.2 arm64, Python 3.13.4, HiGHS 1.12.0, NetworkX 3.6.1, NumPy 2.3.5 and SciPy 1.18.0 without the optional native extension. To reproduce a pair from the branch checkout, point the harness at each source tree and repeat with `--feasible` for the second mode.

```sh
baseline=$(mktemp -d)
git archive f2476f5 steinerpy | tar -xf - -C "$baseline"
for root in "$baseline" .; do
  PYTHONHASHSEED=0 STEINERPY_THREADS=1 python -m benchmarks.profiling.profile_variants \
    --source-root "$root" --threads 1 --repeats 5 --case directed
done
```

Omit `--case directed` for the standard suite. For supplemental synthetic cases use `--case` with the CSV case name and `--size` with its node count. For SteinLib use the input path, e.g. `--case benchmarks/data/D/d20.stp`. Set `--repeats` from the CSV.
