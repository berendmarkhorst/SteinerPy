# Early feasible incumbent and cooperative heuristic budget

Branch `codex/heuristic-incumbent` builds on `codex/heuristic-memory`.

Heuristic calls build a normal-cost predecessor-tree candidate before ascent. Ascent can stop between iterations while retaining its current valid lower bound and matching residual costs. Forest groups share the remaining residual budget and every group still receives a feasible path candidate. Shared edges count once. The SciPy and NetworkX reconstruction paths stop when they meet an already recovered path; the NetworkX fallback stores predecessors rather than complete source-to-every-node paths.

`get_solution(exact=False, time_limit=...)` passes a monotonic deadline through plain and PC heuristic paths. This is a **cooperative budget**, not a hard process timeout: initial feasibility construction, graph transformation and in-progress graph routines can overrun it. Construction/preprocessing precedes this heuristic solve budget. Deadline-aware heuristic root attempts run serially so worker processes cannot outlive the budget; unbudgeted ascent retains its parallel option. Exact solver timing is unchanged.

Kou/Mehlhorn portfolio candidates are skipped above 2,000 nodes, Kou is also skipped when `n * terminal_count**2 > 4,000,000`, and no new optional stage starts after the deadline. The PC cleanup portfolio has the same 2,000-node guard. These are conservative guards against full-path storage, not a global memory limit. Large-instance portfolio quality can therefore differ; the nonnegative-cost predecessor candidate and dual certificate remain available. Opt-in local/implied-profit searches retain their existing behavior if started before the deadline.

Fresh-process measurements on a 4,000-node unit-cost undirected path, terminals at both ends, `preprocess=False`, three alternating repetitions, requested budget 0.05 seconds:

| Version | Solve time (s), median | Peak RSS (MiB), median | Objective | Returned gap, median |
|---|---:|---:|---:|---:|
| Main `626bfd6` | 1.431 | 591.36 | 3,999 | 0 |
| Memory cap/skip only | 1.276 | 258.16 | 3,999 | 0 |
| Early incumbent and budget | 0.0566 | 82.97 | 3,999 | 0.8205 |

All selected subgraphs were independently checked for connectivity and cost. The new path finds the same optimum in this example but does **not** finish proving it within the budget. This is a demonstration of returning an incumbent promptly, not an equal-proof runtime comparison. Raw measurements are in `results.json`; `measure.py CHECKOUT N SECONDS` reproduces a single observation (macOS RSS units).

Full suite: **4,071 passed, 26 skipped, 6 failed**, followed by **337 passed, 10 skipped** in the affected ascent/PC/cache suites after the final portfolio adjustments, then **88 passed, 10 skipped** in the ascent suite including the completed-candidate deadline regression. The six full-suite failures are the same installed-NetworkX hypercube construction failures reproduced on unchanged main. The focused run includes the additional guard test. Tests cover stopped partial duals, zero-budget feasibility for directed/undirected trees and forests, both shortest-path implementations, and zero-budget rooted/unrooted PC gaps against brute-force oracles. An existing portfolio case improved from cost 31 to 29; its assertion now permits a cheaper feasible result.

This branch does not add a new exact-solver warm-start API, rewrite the ascent kernel, or claim that all archived memory failures are solved. Snellius was offline; all execution was local. The separate [research note](../pcst-ml-research.md) identifies strong subtree pruning as the next small PC improvement and assesses learned warm starts.
