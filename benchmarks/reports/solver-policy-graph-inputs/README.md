# Decision policies, graph storage, and issue audit

Checked 2026-12-27 against main `626bfd6` and the separate local performance branches. This note proposes experiments; no learned policy or graph-input API has been implemented.

## A decision tree is a good model, but first establish an opportunity

The most useful first policy would decide whether to run **selected-node connectivity strengthening**. Start with two actions: the existing formulation, or the same formulation plus the valid selected-node cuts. Keep the original flows and all feasibility constraints in both actions. A depth-2/3 cost-sensitive tree is enough for an initial experiment; its inference can eventually be a few ordinary comparisons, without a runtime ML dependency. The policy must choose computational effort, never mathematical validity.

There is relevant primary literature, including an explicit decision-tree precedent:

| Work | Evidence and relevance |
|---|---|
| [Vilas Boas et al., Optimal Decision Trees for the Algorithm Selection Problem, 2019](https://arxiv.org/abs/1907.02211) | Builds decision trees selecting LP algorithm configurations with integer programming. Establishes that interpretable trees are a serious algorithm-selection method; its CBC/MIPLIB results do not establish a SteinerPy gain. A greedy shallow tree is a cheaper first baseline than optimal tree training. |
| [Paulus et al., NeuralCut, ICML 2022](https://proceedings.mlr.press/v162/paulus22a.html) | Learns to imitate an expensive lookahead cut-selection expert. Supports using offline measurements to avoid expensive online decisions; selecting individual cuts is a different action space from enabling our whole separator. |
| [Li et al., Learning to Configure Separators in Branch-and-Cut, NeurIPS 2023](https://papers.neurips.cc/paper_files/paper/2023/hash/bcdec1c2d60f94a93b6e36f937aa0530-Abstract-Conference.html) | Learns instance-dependent separator configurations after restricting the action space. This is the closest architectural precedent for a small portfolio of valid strengthening modes. |
| [Kuş et al., Frugal Algorithm Selection, CP 2024](https://arxiv.org/abs/2405.11059) | Studies reducing expensive training labels through active selection, timeout prediction and progressively increased limits. Relevant because collecting matched solver runs will cost more than fitting a small tree. |
| [Ye et al., DynSep, NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/c88f029bcf6d62b57a17ae88101ac7d0-Abstract-Conference.html) | Selects separators and stopping times dynamically with reinforcement learning. Supports a later policy using observed separation benefit, but its transformer/SCIP integration is much larger than the first experiment needed here. |

### What the current measurements actually permit

I recalculated selection headroom from `codex/selected-node-cuts`'s `benchmarks/reports/connectivity/selected-node-local/results.json.gz`. Exclude LP diagnostics and the infeasible case; take each configuration's median over its two full MIP runs, then sum across the 20 feasible case/seed combinations:

| Choice | Sum of case median runtimes |
|---|---:|
| Always baseline | 10.336763 s |
| Always selected-node candidate | 10.290098 s |
| Perfect per-instance choice between those two | 10.208737 s |

Even an oracle saves only **0.7907%** over the best fixed configuration on these measurements, before feature extraction. This is a descriptive ceiling for these two measured configurations on this small sample, not a population bound. Many cases finish before the adaptive cut trigger; timing noise can explain much of the apparent opportunity. The separate LP diagnostics improve only two of 20 feasible cases. **Do not fit or deploy a policy from this sample.** It does not measure always-on separation, different round budgets, or a full heuristic portfolio.

The existing Snellius rows are not independent labelled choices: repeated runs and API pairs often reuse the same underlying graph and backend. Keep all derived configurations/repeats of one graph together, and hold out entire generator/problem families. The evaluation discipline follows the algorithm-performance matrices and feature-cost accounting of [ASlib](https://arxiv.org/abs/1506.02465).

### Concrete next experiment

1. Collect paired runs on larger/harder instances with rewarded optional nodes, plus ordinary ST/forest/group holdouts. Initially keep HiGHS and Gurobi separate and fix threads, machine, limits and solver version. Compare baseline and optional cuts under equal end-to-end budgets; include cases that time out or lack an incumbent. Measure always-on versus adaptive separation as a separate configuration experiment before expanding the policy actions.
2. Compute the best fixed configuration and the virtual-best choice first. If their difference is negligible, stop. The current sample fails this gate.
3. Use cheap features already available during construction: node/edge counts, terminal and reward fractions, number of groups, root mode, directedness, cost/prize summaries, active constraints, and estimated flow-variable count. Reuse existing scans; avoid all-pairs distances or copied graphs.
4. Fit a depth-2/3 tree to minimize paired solve cost or predict each action's cost. Weight decisions by their consequences: a millisecond tie should not count as much as a timeout. Record no-incumbent and memory failures separately; capped-runtime/PAR-2 labels are only a training convention, not a substitute for reporting solved counts, bounds, quality and RSS.
5. Compare against always-baseline, best-fixed, and a hand-written rule such as enabling cuts only when optional rewarded vertices exist. That rule is an experimental competitor, not a proven default. Promote a learned tree only if it wins on unseen families after feature/probe overhead and does not increase failure rates.

A possible *untrained* policy shape is: reject unsupported configurations through existing deterministic eligibility checks; use graph/formulation statistics to decide whether separation deserves time; otherwise retain the current path. Thresholds must come from held-out experiments, not invented constants. Avoid an unconditional one-second diagnostic solve. If a later policy uses fractional support, gap, cut violation or bound improvement per second, obtain them from work already performed and count any extra LP/probe time. Backend LP state must not be assumed reusable by the following MIP solve.

Heuristic scheduling is a separate target: after a common cheap feasible seed, choose additional ascent, an eligible NetworkX candidate, or PC refinement within the remaining budget. Measure action benefit from the *same current incumbent*, since local search and candidate order interact. Judge time to feasible solution, final quality and incumbent-quality trajectory, not runtime alone. This is more promising than directly predicting a full Steiner tree when training data are limited, but its headroom has not yet been measured. A learned warm start still cannot fix graph-storage or flow-model memory by itself.

## Alternatives to NetworkX input

General graph input currently requires `nx.Graph`/`nx.DiGraph` (`_problem_spec.py:135`). Passing an edge list or SciPy CSR directly raises `TypeError`. Rectilinear input accepts points but builds a NetworkX Hanan grid internally. Users can already convert a sparse matrix with [NetworkX's `from_scipy_sparse_array`](https://networkx.org/documentation/stable/reference/generated/networkx.convert_matrix.from_scipy_sparse_array.html), but this still materializes NetworkX and can temporarily retain both representations.

**Recommended future addition: typed edge arrays, with CSR as an adapter to the same compact internal representation.** An input contract could use `(tails, heads, costs, n_nodes, directed, node_labels)` plus existing feature arguments. Explicit `n_nodes` preserves isolated terminals; dense integer IDs address storage while a reverse label map preserves the public API. Edge arrays make original-edge reconstruction and zero-cost edges explicit; CSR supports the existing static shortest-path and cut kernels.

The local representation check in `graph-input-measurement.py` uses one weighted undirected graph with 50,000 nodes and 100,000 edges:

| Representation | Storage measured |
|---|---:|
| NetworkX Graph | 42.35 MiB live traced allocations after imports/GC |
| Two int32 endpoint arrays and float64 costs | 1.53 MiB numeric payload |
| Symmetric CSR, int32 indices and float64 costs | 2.48 MiB numeric payload |

These are different representation storage metrics, **not measured process RSS or end-to-end solver savings**. They exclude imports, solver models, label mappings, array-wrapper overhead and conversion temporaries. End-to-end improvements will be smaller and require measurement. Raw results and environment are in `graph-input-measurement.json`.

The code currently retains additional topology:

- `objects.py:103` retains the original graph; `graph_reducer.py:673` copies it for reduction.
- `_problem_dispatch.py:177` snapshots graphs for composed problems.
- `objects.py:206` materializes edge/arc tuples; `_selection_model.py:48` creates solver dictionaries.
- `_fastgraph.py:68`'s `ArcCSR` retains Python arc lists, index maps and adjacency lists alongside arrays. It is an accelerator cache today, not an alternative authoritative graph store.

A low-memory input therefore needs to stay compact through model construction and solution reconstruction. A conversion-only `from_edges` constructor would improve usability, but should not be advertised as a memory optimization. A realistic incremental implementation would first support one existing plain ST path with arrays and reconstruction, retain NetworkX for compatibility/unsupported feature paths, and measure conversion, preprocessing, model construction and peak RSS separately. Supporting every mutable reduction and composed feature immediately would make the change much larger.

Other options are [rustworkx](https://www.rustworkx.org/networkx.html), [python-igraph](https://igraph.org/python/versions/latest/api/igraph.Graph.html) and [NetworKit](https://networkit.github.io/dev-docs/python_api/graph.html). They provide compiled graph storage/algorithms, but add an API/dependency to maintain and have no direct SteinerPy compatibility. Converting them to NetworkX would retain the current internal overhead. NumPy/SciPy are already dependencies and match the existing CSR kernels, making them the smallest first addition. [NetworkX backend dispatch](https://networkx.org/documentation/stable/reference/backends.html) does not transparently rewrite our direct adjacency accesses, graph mutation and type checks; cached backend conversions can also increase memory.

Future correctness contracts must specify stored zero-cost edges versus missing edges, asymmetric CSR/directed orientation, duplicate edges (ordinary sparse constructors sum duplicates), arbitrary labels, isolated vertices, edge-ID reconstruction and ownership/cache invalidation. Dense adjacency is unsuitable for large sparse instances. See [SciPy graph representations](https://docs.scipy.org/doc/scipy/reference/sparse.csgraph.html) and [CSR semantics](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.csr_array.html).

## GitHub issue audit

The live repository had exactly five open issues; remote and local main both pointed to `626bfd62947d89b91ee5a4be01048d4d5fc5eea4`. **None meets its completion criteria, so none was closed.** No issue bodies or comments were changed.

| Issue | Remaining work |
|---|---|
| [#109: application showcases](https://github.com/berendmarkhorst/SteinerPy/issues/109) | Requires a runnable end-to-end application with documented real-world data. The existing synthetic tutorials are explicitly excluded from the remaining scope. |
| [#106: classic hard-PACE performance](https://github.com/berendmarkhorst/SteinerPy/issues/106) | Local performance branches are unmerged, and the classic exact-path deadline/holdout/matched-benchmark criteria are not all complete. Snellius is offline. |
| [#102: organization](https://github.com/berendmarkhorst/SteinerPy/issues/102) | Live repository ownership is still `berendmarkhorst`, account type `User`. |
| [#100: additional variants](https://github.com/berendmarkhorst/SteinerPy/issues/100) | Per-node degree dictionaries and 3D rectilinear points remain unsupported; validation and 2D coordinate unpacking reproduce this. |
| [#76: dedicated website](https://github.com/berendmarkhorst/SteinerPy/issues/76) | The docs site predates this issue; subsequent docs improvements do not establish delivery of the requested standalone project website. The proposed custom domain could not be verified. Retiring the goal would be a product decision, not a completed-issue closure. |

No graph-input implementation, learned model, dependency, push, merge, or Snellius run was added during this follow-up.
