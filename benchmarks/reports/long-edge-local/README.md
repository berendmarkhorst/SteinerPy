# Local long-edge-search comparison

An earlier local PACE comparison identified Track1/052 preprocessing as a bottleneck. This change stops each bounded Python Dijkstra search once no unresolved incident edge can still acquire a strictly cheaper-path witness. It returns the same deletions under the same settled-node cap. It speeds up an existing reduction test; it does not introduce stronger reductions.

## Paired results

These are two alternating repeats per arm on three fixed PACE instances, with fresh worker processes and no overlapping solver work. Times are whole-worker wall times, including imports, input parsing, preprocessing, solving and original-tree validation. RSS is process peak memory, not just NumPy array storage.

| PACE instance | Baseline median wall (s) | Changed median wall (s) | Baseline median peak RSS (MiB) | Changed median peak RSS (MiB) | Validated optimum |
|---|---:|---:|---:|---:|---:|
| Track1/001 | 0.387 | 0.385 | 78.6 | 78.6 | 503 |
| Track1/052 | 23.907 | 18.984 | 158.6 | 166.0 | 25 |
| Track2/001 | 0.650 | 0.644 | 87.3 | 87.2 | 1086 |

Track1/052's median wall time decreased **20.6%**. Its median preprocessing time decreased from 23.103 to 18.149 seconds; DP solve time remained about 0.27 seconds. Maximum observed RSS was 165.4 versus 166.7 MiB. The two quick controls showed similar total runtimes. Two repeats and one targeted hotspot do not establish a general speedup or a statistically precise memory difference.

All twelve observations finished with a validated original-edge tree and a zero reported gap, matching the published optimum. Across both arms and both repeats, each instance had the same ordered weighted reduced-edge hash, node/edge/terminal counts and fixed cost. Track1/052 retained 2,500 nodes, 23,171 edges and ten terminals in both arms. Full original certificates, dimensions, phase timings and per-run provenance are in [results.json](results.json); [summary.json](summary.json) contains derived medians and maxima.

## Code and correctness

The baseline is `99a14a48d1bf883db48d8945c8084425053b6021`. The measured candidate was subsequently committed as `41fd2c8`; every recorded solver-file hash matches that commit, as recorded in [source-provenance.json](source-provenance.json).

A tentative Dijkstra distance is already a concrete-path witness. Once the smallest valid queue distance is no smaller than every unresolved incident-edge threshold, nonnegative future relaxations cannot certify another deletion. The optimization preserves settlement order up to that stopping point, the original finite work cap, strict tolerance and returned edge order.

The focused reduction suite passed **255 tests, with six skipped**. It includes all 729 four-node absent/zero/unit-edge graphs against an independent shortest-path oracle, mixed node labels, strict tolerance and self-loops. Sixty randomized finite-cap configurations additionally compare the new worker's exact returned list against a frozen copy of the previous bounded search. An independent read-only review found no correctness issue.

## Protocol and reproduction

The host was the same Apple M4 with 16 GiB RAM used in the expanded PACE report, running macOS 26.6.2 arm64, Python 3.13.4, NetworkX 3.5, NumPy 2.4.2, SciPy 1.17.0 and highspy 1.12.0. Threads and Python hash seed were pinned to one and zero respectively; reduction/ascent job counts were one. `STEINERPY_DW_MAX_TERMINALS=10` was explicitly fixed for this experiment, isolating the reduction change from later DP-dispatch work. Decomposition and dual-ascent fallback were disabled.

The external supervisor enforced a 30-second whole-worker wall limit and sampled RSS every 50 ms against a 4 GiB guard. Final worker `ru_maxrss` supplements sampled RSS. On macOS this is a sampled guard, not a hard address-space limit. No run approached either limit except the deliberately expensive preprocessing case, which still completed in every repeat.

The frozen `selection.json` inherits a generic DP-stage `selection_rule` and default `prior_known: false` fields; those fields do not describe the long-edge selection. The actual three fixed cases listed above are authoritative, and Track1/052 was intentionally selected from the previously observed preprocessing hotspot. These frozen metadata are preserved rather than rewritten after measurement.

Input instances and official reference CSVs come from [the PACE 2018 dataset](https://github.com/PACE-challenge/SteinerTree-PACE-2018-instances/tree/4df73cea9c311faea7d03e6d6bffa8733c34a1aa), pinned at that commit. [selection.json](selection.json) records the three inputs and their hashes; the CSV files are included with the hashes verified by the driver. [pool-manifest.json](pool-manifest.json) preserves the larger predeclared pool metadata that the executed wrapper loaded before selecting the long-edge stage. The input graph files are not included.

[measure.py](measure.py) and [supervisor.py](supervisor.py) are exact copies of the executed, independently reviewed wrappers, with SHA256 values `13b5a514333884c4cb5b638088df5b2d0664e8924cf23427a51ae88cbe86b953` and `f4d32a9bc208f6b241ae53420b4a9256549512119b5dd1fff47c21004cf2db31`. They retain their executed temporary checkout/input paths. For exact-layout replay, create clean checkouts at the `BASELINE` and `REDUCTION` paths specified near the top of `measure.py`, restore the pinned inputs/CSV files at `OLD_INPUTS`, restore the pool graph files at their manifest paths, and place `pool-manifest.json` as `POOL/manifest.json`. Place the two wrappers together in an empty output directory and run:

```sh
PYTHONDONTWRITEBYTECODE=1 python3 measure.py long-edge
```

A relocated replay may adjust the checkout/input constants and manifest paths before running; preserve this frozen copy and report the resulting new hashes. The wrapper rejects stale cached rows when their identity changes. All published scored rows here come from the frozen files above. Broader DP screening and dispatch changes are separate experiments, not part of this comparison.
