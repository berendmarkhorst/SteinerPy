# Bounded ascent history: local validation

Branch `codex/heuristic-memory`, based on `626bfd6`; implementation commit `97e4eaa`.

Heuristic entry points for tree, forest and both PC variants request no seed-cut history. Exact ascent defaults to at most 100,000 retained vertex memberships, shared across forest groups. Bounds, residual costs and primal construction remain independent of recording. `cut_limit=None` explicitly requests complete history. Parallel workers receive the same recording policy, and a reused preprocessing result is trimmed for its consumer.

The stress test is the directed path ascent from root 0 to terminal n−1 with unit costs. Each run uses a fresh process, with three repetitions and alternating ordering. These are isolated kernel measurements, not PACE or full-solver claims. On macOS ARM64/Python 3.13.4, at n=4,000:

| Recording | Peak process RSS (MiB) | Retained cut containers (MiB) | Vertex memberships | Ascent time (s) |
|---|---:|---:|---:|---:|
| Baseline, complete history | 405.53 | 330.19 | 7,998,000 | 1.105 |
| Default cap | 78.09 | 4.41 | 99,681 | 0.989 |
| Heuristic, no history | 73.69 | 0.00005 | 0 | 0.955 |

All rows return the same lower bound, 3,999. No-history peak RSS is about **82% lower** (5.5× smaller). The bound calculation still repeatedly visits growing sets: this patch removes quadratic retained history, not quadratic traversal time. Caps on seed rows can change exact MIP runtime even though they cannot change the mathematical optimum; full separation remains in place.

Raw observations and environment metadata are in `path-results.json`. Reproduce one fresh-process observation with:

```sh
python3 benchmarks/reports/heuristic-memory-local/measure.py /path/to/checkout 4000 baseline
python3 benchmarks/reports/heuristic-memory-local/measure.py /path/to/checkout 4000 capped
python3 benchmarks/reports/heuristic-memory-local/measure.py /path/to/checkout 4000 none
```

The RSS conversion in this small harness is for macOS (`ru_maxrss` in bytes). Linux requires KiB-to-MiB conversion instead.

Validation: full suite **4,003 passed, 26 skipped, 6 failed** before the additional cache-consumption test; the latter passed with all ten preprocessing-ascent tests. The six failures reproduce on unchanged main and originate in the installed NetworkX hypercube/grid generator (`TypeError: 'bool' object is not iterable`), in `test_benchmark_uniform`, `test_uniform_selection` and `test_uniform_selection_benchmark`. New checks verify exact bound/residual/primal parity, a forest-wide membership budget, no frozenset allocations when recording is disabled, worker propagation, and reuse without another ascent.

No Snellius execution was attempted. This local stress case establishes the storage mechanism; it does not establish how many of the archived PACE failures are cured.
