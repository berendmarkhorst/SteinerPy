# Solver-aware graph reductions and formulations

Relative to [the first separator DP revision](reductions.md) (`8a4c3d2`),
all 23 paired exact PACE calls finished faster, with a median speedup of
1.14× and total construction and solve time falling from 6.40 to 3.81 s.
All 23 matched the reference with a zero gap. These are targeted cases with
one observation per revision. Small differences can reflect timing noise.

Mean construction and solve times on the paired sample are shown below.
The exact and heuristic samples differ, so compare revisions within each mode.

| Track | Exact cases | Exact mean ms before → after | Heuristic cases | Heuristic mean ms before → after |
|---|---:|---:|---:|---:|
| T1 | 6 | 233.7 → 180.6 | 2 | 622.8 → 519.3 |
| T2 | 15 | 163.2 → 133.5 | 10 | 482.7 → 214.0 |
| T3 | 2 | 1,273.4 → 362.5 | 1 | 991.1 → 534.0 |

## What saved time

| Case | Mode | Previous ms | Updated ms | Peak MiB before → after |
|---|---|---:|---:|---:|
| T1/052 | Exact | 459 | 230 | 161 → 150 |
| T1/066 | Exact | 58 | 24 | 86 → 87 |
| T2/037 | Exact | 293 | 202 | 84 → 83 |
| T3/009 | Exact | 2,347 | 553 | 101 → 90 |
| T2/026 | Heuristic | 1,456 | 456 | 147 → 120 |
| T2/197 | Heuristic | 1,539 | 586 | 107 → 106 |

- **Few terminals.** Checking DP eligibility before the first Voronoi search
  avoids scanning 62,500 edges multiple times on T1/052.
- **Small separators.** T2/037 stopped reductions at 578 vertices. Continuing
  to 556 cost more than it saved during elimination. In a separate pilot,
  ordering by the supplied decomposition after filtering out removed vertices
  gave width 19 on that reduced graph. Greedy elimination achieved width 8.
- **Better bounds.** On T3/009, optimizing a subset of edges on saturated
  paths gave a cheaper feasible tree. This let the dual test shrink the
  graph to 429 vertices, down from 756 with the previous incumbent.
  The restricted optimum alone supplies no global proof.
- **Threaded reductions.** On the original T3/009 graph, a standalone
  long-edge pass took 397 ms in Python, 43 ms with one native thread and
  15 ms with four. T2/197 took 590, 68 and 31 ms respectively. These
  are three-run medians with the same settlement cap and deletion order.

With `exact=False`, 12 of 13 calls ran faster and the median speedup was
1.24×. Twelve trees improved and T1/052 tied. Four small-separator solves
proved optimality. T2/022 took 144 ms versus 128 ms and improved its
objective from 11,136,828 to 10,883,197, seven above the optimum.
The [paired measurements](scheduling.csv) include every cost, gap and time.

## Other variants

On 18 exact [composed instances](composition.csv), the median ratio of
previous to updated time was **5.64× with HiGHS and 2.27× with Gurobi**.
The exact model can use a common orientation for mandatory flows from one
root. An undirected group component can choose a root from its smallest
mandatory group. These changes improved 16 of 18 HiGHS cases and all 18
Gurobi cases. HiGHS slowed by 2.5 ms on degree-hops seed 44 and by 0.5 ms
on terminal-leaves seed 44. Every updated solve proved the optimum.
One previous HiGHS trial returned an unproven 107 on resource-tree seed 42
where the optimum was 96. This trial is included in the timing median.
First-feasible solves retain the previous formulation because the stronger
relaxation sometimes gave more expensive first solutions.

On a directed four-way tree of height five, only 14 of 1,365 vertices could
participate in root-to-group paths. Filtering before node splitting cut the
median HiGHS call from 180 to 7 ms with the same optimum of 13. The
bidirected control kept all vertices and took 414 ms versus 423 ms.

For large single-root directed trees, Gurobi can reuse one variable per
arc for selection, orientation and group membership. Prize-collecting and
maximum-weight heuristics now build a smaller adjacency for pruning.
Prize insertion stores predecessors and reconstructs just the paths it uses.
The objectives and gaps matched across revisions in all eight cases below.

| Instance | Mode | Median ms before → after | Peak MiB before → after |
|---|---|---:|---:|
| Directed, 600 nodes | Gurobi exact | 283 → 279 | 146.2 → 129.9 |
| Directed, 800 nodes | Gurobi exact | 1,121 → 748 | 239.9 → 152.8 |
| Directed, 1,000 nodes | Gurobi exact | 2,359 → 2,015 | 301.9 → 183.7 |
| Directed, 1,200 nodes | Gurobi exact | 1,832 → 1,457 | 354.2 → 249.5 |
| PCSPG-JMP P400 | Heuristic | 60.2 → 23.9 | 81.4 → 81.5 |
| PCSPG-JMP K400 | Heuristic | 35.6 → 18.9 | 81.3 → 81.4 |
| Prize-collecting, 8,000 nodes | Heuristic | 1,174 → 869 | 160.0 → 154.6 |
| Maximum-weight, 8,000 nodes | Heuristic | 676 → 562 | 164.5 → 164.0 |

## Same-host comparison with SCIP-Jack 2.0

Both solvers proved six of seven optima and returned seven valid trees.
On the six proofs, the median ratio of SteinerPy to SCIP-Jack wall time
was **2.37×**. Charging the full 16 s limit for the unproven case gives
mean times of 2.96 s and 2.56 s, respectively.

| PACE | SteinerPy wall s | SCIP-Jack wall s | SteinerPy peak MiB | SCIP-Jack peak MiB |
|---|---:|---:|---:|---:|
| T1/052 | 0.815 | 0.378 | 151 | 72 |
| T1/080 | 0.978 | 0.385 | 150 | 45 |
| T2/014 | 0.539 | 0.221 | 90 | 45 |
| T2/026 | 0.859 | 0.373 | 120 | 62 |
| T2/037 | 0.594 | 0.277 | 85 | 43 |
| T2/197 | 14.582 | 14.373 | 342 | 362 |
| T3/009 | 0.965 | 0.272 | 92 | 45 |

On T2/197 the reference is 111,005. SteinerPy returned 120,420 with a
10.58% certified gap and SCIP-Jack returned 111,217 with a 1.09% gap
relative to its incumbent. The new start gives SteinerPy a tree even when
the LP consumes the search budget. This case timed out in the earlier study.

In a separate check on T2/197, both HiGHS and Gurobi returned that same
validated cost and gap with `time_limit=5` and one thread. The solve calls
took 5.74 s and 5.45 s respectively, excluding construction. This check ran
alongside the test suite. Use an external deadline for a hard wall limit.

## Measurement protocol

All runs used macOS arm64 on an Apple M4 with Python 3.13.4, NetworkX 3.5,
HiGHS 1.12.0 and Gurobi 12.0.2. The PACE files come from the
[pinned dataset](https://github.com/PACE-challenge/SteinerTree-PACE-2018-instances/tree/4df73cea9c311faea7d03e6d6bffa8733c34a1aa).
Every returned PACE tree passed the original-edge, terminal, objective
and bound checks in [the PACE runner](../../pace2018.py).

- For the paired table, use each revision's native extension, Python hash
  seed zero, one BLAS, reduction and ascent worker, and four solver threads.
  Run each revision in a fresh process, previous first. Read the graph using
  `benchmarks.stp_parser.read_stp`, then time construction of
  `Problem(graph, terminal_groups=groups)` through
  `get_solution(time_limit=15, threads=4, exact=...)`. The external limit
  was 16 s. Peak RSS includes imports, graph reading and validation.
- For the composed table use [make_case](../../profile_composition.py)
  with each listed name and seed, setting `preprocess=True` for groups
  and degree-hops. Use the portable installation, one solver thread and
  a 6 s limit. Times include construction and decoding. The table reports
  medians of three alternating passes per solver, one process per pass.
  The directed example uses `nx.balanced_tree(4, 5, create_using=nx.DiGraph)`,
  root 0, groups `[[341,342],[1024,1025]]`, node costs `{1:3}` and hop limit 12.
- For directed Gurobi runs, use `many-terminals` from the
  [variant profiler](../../profiling/profile_variants.py) at the listed sizes.
  Use the same updated native extension in both revisions, one thread and
  a 10 s limit. Times and peak RSS are medians of three fresh processes
  per revision, alternating order. Times include construction and solving.
- For the four prize and weight rows, use the portable install and
  `exact=False`. Measure peak RSS after one warm-up, then take the median
  time for three calls including construction. Read P400 and K400 using
  `read_pcspg`. For the 8,000-node inputs, use
  `nx.watts_strogatz_graph(8000, 6, 0.35, seed=44)` and assign edge weights
  in iteration order with `rng.randrange(1, 21)` from `random.Random(44)`.
  Give each positive even vertex `v` prize `7 + v % 11`. Use the first vertex
  as the singleton group and `penalty_cost=0` for prize collecting. For
  maximum weight, give the remaining vertices weight −4.
- For the head-to-head table we rebuilt the [archived SCIP-Jack source](../pace-expanded-local/scip-build.json)
  with SCIP 8.0.2 and SoPlex 6.0.2. The [supervisor](../pace-expanded-local/measure.py)
  ran each configuration once with one thread, one reduction/ascent worker,
  a 4 GiB RSS guard sampled every 50 ms and a 16 s wall limit. SteinerPy
  used HiGHS with its native extension and default DP thresholds. Both
  workers reserve two seconds for validation. Wall times include imports,
  parsing, solving and validation. Peak RSS includes the validation worker
  and any concurrent native child. The solvers use different wrappers.
  This small selection cannot estimate a full-track ranking.
