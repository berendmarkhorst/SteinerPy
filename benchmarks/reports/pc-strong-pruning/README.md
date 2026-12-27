# Whole-subtree pruning: local validation

Branch `codex/pc-strong-pruning`, implementation commit `432fa31`, based independently on main `626bfd6`. It can be reviewed separately from the memory, incumbent and selected-node-cut branches. No pcst_fast dependency is added.

`refine_pcstp_tree` now uses an iterative dynamic program to retain the best connected subtree of its induced minimum spanning tree. This replaces repeated removal of individual leaves. The same shared cleanup is used by the classic undirected PC heuristic and the PC reduction upper bound; directed and constrained/composed paths retain their existing handling. Trial cleanup results are accepted only when their original objective does not increase.

For an arbitrary rooting of a forest, define:

```
payoff[v] = prize[v] + sum(max(0, payoff[u] - cost(v,u)))
```

where `u` ranges over the children of `v`. Every connected subtree has one highest vertex in this rooting, so comparing the payoffs of all vertices and the empty solution finds the best subtree without rerooting. Reconstruction follows only beneficial child contributions. The pruning helper takes linear time and memory, handles singletons, forests, signed edge costs and arbitrary hashable labels, and does not recurse. Signed prizes follow the existing cleanup objective (collected prizes are subtracted); classic PC inputs and transformed MWCS prizes are nonnegative.

This is **optimal pruning within the supplied forest**, not a globally exact PCST solver or an additional approximation guarantee. The full cleanup still includes induced MSTs, shortest paths and repeated local-search rounds, so only the pruning stage has the stated linear complexity. A different sequence of local-search moves need not universally dominate the previous heuristic, although every accepted result is no worse than its own input tree.

The idea follows strong pruning in [Hegde, Indyk and Schmidt's fast PCST paper](https://people.csail.mit.edu/ludwigs/papers/dimacs14_fastpcst.pdf), section 2.1, and its use by [pcst_fast](https://github.com/fraenkel-lab/pcst_fast). This is an independent implementation of the tree recurrence, using the existing SteinerPy objective and portfolio; it does not import the GW growth algorithm. Unlike the earlier research note's proposed rerooting approach, evaluating every possible highest vertex is sufficient here.

## Quality and runtime observations

The motivating regression has edges `r-t:1, r-u:5, u-a:1, u-b:1` and prizes `r:10, t:10, u:0, a:3, b:3`. Individual prize leaves pay for their own edges, so the former cleanup keeps the whole tree with objective **8**. Strong pruning retains only `r-t`, with objective **7**, including six units of forgone prizes. The reduction upper-bound caller also obtains 7.

For 32 deterministic random connected graphs (30 vertices, 74 edges; seeds 0–31), both full cleanup versions start with the same spanning tree. The new cleanup improves **16**, ties **16**, and worsens **0**. All outputs have their objective and tree connectivity checked. This is a small synthetic quality check, not a representative PACE/PCST benchmark or a claim about all graphs.

Mean objective falls from 83.0625 to 80.8125. On these tiny graphs the extra pruning work costs time: the single recorded cleanup calls total 0.01480 s for the former version versus 0.02140 s for strong pruning across all 32 cases. Those short, fixed-order calls are only a rough overhead observation, not a stable runtime benchmark. The large-path diagnostic below concerns a different, unfavorable scan pattern and should not be used to imply a universal speedup.

The following diagnostic isolates the pruning kernel on an input-order-sensitive path with prize only at vertex 0. The former loop repeatedly scans all remaining vertices and removes the last leaf; the new DP processes the path once. Each timing is a median of three calls, excluding identical pre-call graph copies:

| Path vertices | Former leaf-pruning loop | Strong pruning |
|---:|---:|---:|
| 1,000 | 0.06630 s | 0.000453 s |
| 2,000 | 0.26966 s | 0.000981 s |
| 4,000 | 1.08121 s | 0.002027 s |

Both kernels return the same singleton in this diagnostic. These intentionally unfavorable leaf-loop timings show the eliminated quadratic scan pattern; **they are not whole-solver speedups**. End-to-end memory and Snellius performance have not been measured for this branch. Python 3.13.4, NetworkX 3.5, macOS arm64; full observations are in `results.json`.

Reproduce the quality/kernel check:

```sh
PYTHONDONTWRITEBYTECODE=1 STEINERPY_THREADS=1 python3 \
  benchmarks/reports/pc-strong-pruning/measure.py --baseline /path/to/unchanged/main
```

## Verification

- Focused PC transform/reduction, directed-PC and new pruning tests: **560 passed**.
- Full suite: **4,085 passed, 26 skipped, six pre-existing failures**. All six are the installed NetworkX hypercube/grid generator raising `TypeError: 'bool' object is not iterable`, reproduced on unchanged main. They occur in uniform benchmark tests, outside this change.
- New tests enumerate every connected subset plus empty on 64 small random signed forests, verify the winning subtree rather than assuming a root, exercise custom weights, mixed labels, negative costs, singleton/empty outcomes, long-path iterative recovery, idempotent objective and non-worsening refinement. Existing oracle tests cover public PCSTP and MWCS solving and gap validity.
- Independent read-only review found no actionable correctness issue.

No defaults outside the existing PC cleanup, external dependencies, solver formulations, graph-input APIs or learned policies were changed.
