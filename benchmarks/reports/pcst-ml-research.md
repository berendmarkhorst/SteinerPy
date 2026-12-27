# Incumbent construction: pcst_fast and learned warm starts

Research checked 2026-12-27. No machine-learning code or pcst_fast dependency was added.

The next small, concrete addition to the PC heuristic should be **strong subtree pruning**. A learned warm start is worth an experiment for repeated instances from one distribution, but the evidence does not justify making it the next default component of SteinerPy.

## What transfers from pcst_fast

The official implementation has distinct growth and pruning stages. Its strong pruning computes subtree payoffs and chooses the best component root for an unrooted component. That makes pruning useful independently of the growth algorithm: we can apply the idea to trees produced by our existing SAP/primal portfolio. [Implementation](https://github.com/fraenkel-lab/pcst_fast/blob/master/src/pcst_fast.cc).

Our `pc_transform.refine_pcstp_tree` currently uses profitable-node insertion, induced MST, and individual leaf pruning. Leaf pruning can miss an unprofitable whole branch. This was reproduced locally without changing that function:

- Edges: `r-t:1, r-u:5, u-a:1, u-b:1`.
- Prizes: `r:10, t:10, u:0, a:3, b:3`.
- Starting with the whole tree, existing cleanup returns cost **8**. Both prize-bearing leaves pay for their own incident edges, so neither is removed.
- Keeping only `r-t` costs **7**, including the six units of forgone prizes. Removing the entire branch improves the result; the best-singleton fallback costs 16 and misses this improvement too.

For a fixed rooted tree with nonnegative costs/prizes, a postorder dynamic program can decide whether each child's retained subtree pays for its attachment. Rerooting handles the unrooted choice. This optimizes within the supplied tree, not over the full input graph. Hard terminals, degree/hop/resource constraints and directed variants require their own feasibility rules. Start with the existing classic undirected PC path. The source paper describes strong pruning as a linear-time tree dynamic program. [Hegde, Indyk and Schmidt, DIMACS 2014](https://people.csail.mit.edu/ludwigs/papers/dimacs14_fastpcst.pdf).

The larger performance lesson is to process **events and compact cluster state**. The growth implementation uses indexed arrays, mergeable queues and adaptive edge splitting; the paper uses per-cluster queues within a global queue. Our Wong ascent repeatedly traverses a growing saturated ancestor set and incoming boundary. Removing retained history fixes its quadratic storage, but not repeated traversal time. An event-driven growth kernel is a separate algorithmic project, not a small translation of C++ into Python. Its approximation guarantee also does not automatically supply our instance-specific dual certificate. [Algorithm and analysis](https://people.csail.mit.edu/ludwigs/papers/dimacs14_fastpcst.pdf).

An optional pcst_fast candidate remains a sensible comparison before writing another growth kernel. Restrict it to compatible undirected PC instances, map its selected indices back, check feasibility and objective in original coordinates, and keep the cheaper validated incumbent. Its requested number of components does not encode our arbitrary terminal-group forest constraints. The official README distinguishes `gw` and `strong` pruning from intermediate `none`/`simple` outputs, which lack their approximation guarantees. [Official API and guarantees](https://github.com/fraenkel-lab/pcst_fast/blob/master/README.md).

## Would a learned warm start help?

**Possibly, for incumbent quality on a stable instance family; not demonstrated for our mixed suite.** Relevant primary literature supports three different ideas:

| Work | What it establishes | Limit for SteinerPy |
|---|---|---|
| [Ahmed et al., GNN-assisted MCTS, 2023](https://arxiv.org/pdf/2305.00535) | A learned next-Steiner-node predictor plus search improves on a classical 2-approximation. | Experiments use 20/50/80/160-node graphs; separate models are trained for each size. Training reaches roughly 20 hours on I160. This does not establish scaling to PACE Track 3 or a win over our current portfolio. |
| [Huang et al., ConPaS, ICML 2024](https://proceedings.mlr.press/v235/huang24f.html) | Contrastive learning from good and poor/infeasible solutions guides a reduced-MILP search for incumbents. | Requires suitable training solutions and search/repair time. Use predicted fixings only inside a heuristic subproblem; preserve the full exact model. |
| [Liu et al., NeuralSteiner, NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/e6617714485265b9380a5315bf3ba98f-Abstract-Conference.html) | Learns likely Steiner-point locations and postprocesses them for overflow-aware chip routing. | Rectilinear spatial routing is a different distribution and objective from our general graph feature combinations. |
| [Ye et al., DynSep, NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/c88f029bcf6d62b57a17ae88101ac7d0-Abstract-Conference.html) | Learns which separators to activate and when to stop separation. | Suggests learning how to spend a solver budget, rather than only predicting a solution. It is not evidence that the policy transfers to our separators without training and evaluation. |

My inference from our architecture and measurements is that **a small algorithm-selection experiment may have better initial return than a full GNN warm start**. The modular solver already exposes distinct choices: cheap primal construction, ascent, PC refinement, and connectivity strengthening. Graph size, terminal/prize density, enabled features and short probe statistics could predict which component deserves time. A learned policy must choose among valid algorithms; it must not decide mathematical validity or silently drop constraints.

For a solution predictor, predict original node/edge scores and construct or repair a candidate through the existing feature-aware validation path. Then pass only the validated incumbent to the exact solver. This keeps solution identity independent of whichever flow/cut formulation is selected. An incumbent improves the upper bound; it does not repair a weak lower bound or remove flow-model memory consumption.

Before implementation, run a held-out experiment against the cheap predecessor seed, the current portfolio, and strong pruning/pcst_fast on eligible cases. Split by underlying graph family and generation seed, keeping derived feature combinations and repeated measurements together; the thousands of Snellius rows are not thousands of independent training examples. Retain selected edges/nodes as training labels, not just objective summaries. Count feature extraction, inference and repair in wall time, and measure time to first feasible solution, primal integral, final bound/gap, solved count and peak RSS. Report training cost separately and test a different graph size/family. Only promote the learned component if it beats the nonlearned portfolio under the same end-to-end budget.

The scan found useful 2023–2025 primary work, but no verified result establishing that an ML warm start solves our observed memory bottleneck or generally improves this heterogeneous SteinerPy suite. Strong pruning and the bounded-memory incumbent path are the lower-cost next steps.
