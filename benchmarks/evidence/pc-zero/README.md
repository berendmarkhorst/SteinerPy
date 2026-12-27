# PCST zero-cost contraction measurements

Measured on 2026-12-27. Baseline: `9828d839280da130c261eda337daa11cf71d1215`; candidate implementation: `42063f540302ed239489e1cdda3707a9c9875c15`.

Serial runs use one warmup and three timed repetitions per fixture, one HiGHS thread and a 10-second solve limit. Timings include graph copy, construction, transformation, solve and reconstruction; validation is outside the timer. `benchmark_pc_zero.py` generates connected sparse graphs at three sizes and three fixed seeds, with both positive-cost controls and zero-cost virtual-edge variants. Each variant is a separate workload, not an assertion that their optima match each other.

All 162 timed solutions have the same proven optimum as their corresponding baseline and pass checks against original nodes, edges, connectedness, costs and prizes. The median paired speedup on virtual-edge fixtures is **14.1×**, ranging from **7.8× to 28.6×**. Positive-cost controls range from **0.97× to 1.01×**: enabling contraction is slightly slower on most controls. With contraction disabled, median speedup is 0.98× in both workload groups (about 2% slower). This is evidence for the opt-in optimization on zero-edge graphs, not a general speed guarantee or a benchmark of incumbent retention on interrupted solves.

These are synthetic small graphs, not G-Retriever or large real-world datasets. An earlier exploratory run at sizes 40/100/200 with a 30-second limit was interrupted after repeated limits on larger positive-cost cases; it produced no complete comparison and is excluded. No large-instance speed claim is made.

## Paired median wall times

| Zero-edge variant | Base size | Seed | Main (s) | Candidate default (s) | Contracted (s) | Main / contracted |
|---|---:|---:|---:|---:|---:|---:|
| yes | 20 | 7 | 0.07290 | 0.07620 | 0.00838 | 8.70× |
| yes | 20 | 19 | 0.08594 | 0.08781 | 0.01107 | 7.76× |
| yes | 20 | 41 | 0.09808 | 0.10224 | 0.00926 | 10.59× |
| yes | 40 | 7 | 0.26489 | 0.26427 | 0.01881 | 14.08× |
| yes | 40 | 19 | 0.36589 | 0.37165 | 0.02234 | 16.38× |
| yes | 40 | 41 | 0.28973 | 0.29047 | 0.02132 | 13.59× |
| yes | 80 | 7 | 1.54370 | 1.61715 | 0.06574 | 23.48× |
| yes | 80 | 19 | 2.05177 | 2.09127 | 0.07183 | 28.56× |
| yes | 80 | 41 | 1.66686 | 1.66176 | 0.08938 | 18.65× |
| no | 20 | 7 | 0.05859 | 0.05962 | 0.06043 | 0.97× |
| no | 20 | 19 | 0.05267 | 0.05276 | 0.05390 | 0.98× |
| no | 20 | 41 | 0.05605 | 0.05595 | 0.05790 | 0.97× |
| no | 40 | 7 | 0.12010 | 0.12194 | 0.12297 | 0.98× |
| no | 40 | 19 | 0.13710 | 0.14102 | 0.14030 | 0.98× |
| no | 40 | 41 | 0.16591 | 0.16979 | 0.16816 | 0.99× |
| no | 80 | 7 | 0.87455 | 0.89144 | 0.86330 | 1.01× |
| no | 80 | 19 | 0.64380 | 0.66942 | 0.63538 | 1.01× |
| no | 80 | 41 | 0.62535 | 0.62899 | 0.62501 | 1.00× |

## Reproduce

Export each revision's `steinerpy` directory into a separate directory, then run the benchmark from the candidate revision:

```sh
python benchmarks/benchmark_pc_zero.py --source /tmp/pc-baseline --label main --output /tmp/pc-zero-main.json
python benchmarks/benchmark_pc_zero.py --source /tmp/pc-candidate --label candidate-default --output /tmp/pc-zero-default.json
python benchmarks/benchmark_pc_zero.py --source /tmp/pc-candidate --label candidate-contract --contract --output /tmp/pc-zero-contract.json
```

The adjacent JSON files retain every sample, objective, gap, graph size and environment metadata. No imports or startup time is timed.
