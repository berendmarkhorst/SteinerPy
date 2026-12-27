# SCIP-Jack comparison: source, scope, and reproduction

Research checked on 2026-12-27. The local measurements are reported in the accompanying [README](README.md) and result artifact. This note does not substitute published timings for same-machine observations.

## What the supplied chart measures

The image is Figure 2 in Bestuzheva et al., *Enabling Research Through the SCIP Optimization Suite 8.0* (2023), section 5.3. It concerns 200 combined PACE 2018 Track A/B instances. The paper identifies “Commercial” as Gurobi 9.5 and discusses SCIP-Jack 2.0. The official solver page specifies SoPlex 5.0 for its SoPlex column. The hardware is an Intel Xeon E3-1245 at 3.40 GHz with 32 GB RAM; the limit is 3,600 seconds. Means are arithmetic, with each timeout contributing 3,600 seconds. [Paper](https://arxiv.org/pdf/2303.07101), [published DOI](https://doi.org/10.1145/3585516), [official chart and caption](https://scipjack.zib.de/).

| Published configuration | Solved | Mean time relative to SCIP-Jack/Gurobi |
| --- | ---: | ---: |
| Gurobi 9.5 | 67 | 95.95 |
| SPDP | 176 | 17.63 |
| SCIP-Jack/SoPlex | 198 | 1.89 |
| SCIP-Jack/Gurobi 9.5 | 199 | 1.00 |

The figure and surrounding text do not identify a source commit, complete parameter file, or exact public/private filename list. They do not measure Track C, memory consumption, or SteinerPy. These ratios cannot be transferred to our machine, shorter limits, or selected instances. In particular, they are not a measured SCIP-Jack/SteinerPy speed ratio.

PACE's original rules used 1,800 seconds, rather than this later paper's 3,600 seconds. Track 1/A emphasizes few terminals, Track 2/B low treewidth, and Track 3/C heuristic solution quality. Track 2 inputs include a tree decomposition. The official repository now contains both the formerly public and secret instances. [PACE rules and formats](https://pacechallenge.org/2018/steiner-tree/).

## Which version is available

The official site currently lists SCIP-Jack 2.2, released in May 2026, available on request from Daniel Rehfeldt. It supports `.gr` and `.stp`, defaults to SoPlex, and adds a Python interface with NetworkX support. No request or other external message was sent. The [author's public GitHub repository](https://github.com/dRehfeldt/SCIPJack-Steiner-tree-solver) is the older PACE 2018 submission and explicitly recommends using a newer release; it is not the chart's implementation. [Current release/access information](https://scipjack.zib.de/).

A reproducible historical alternative is the official [SCIP Optimization Suite 8.0.2 source archive](https://scipopt.org/download/release/scipoptsuite-8.0.2.tgz). Its full `scip/applications/STP` sources are present, including extended reductions, dynamic programming and decomposition. The archive is from October 2022 and contains SCIP 8.0.2 and SoPlex 6.0.2. The corresponding suite release introduced SCIP-Jack 2.0. Label this comparator **“SCIP-Jack, STP application bundled with SCIP 8.0.2 / SoPlex 6.0.2”**: it is neither the current 2.2 nor an exact reproduction of the chart's SoPlex 5.0 build. [SCIP 8 STP documentation](https://scipopt.org/scip/doc-8.0.0/html/STP_MAIN.php), [release report, section 12.3](https://optimization-online.org/wp-content/uploads/2021/12/8728.pdf).

Archive provenance, verified directly:

```text
URL: https://scipopt.org/download/release/scipoptsuite-8.0.2.tgz
Bytes: 16795624
SHA256: 1cfc8d31b4ef9c12fae535f5c911616491439bb79cdfa39a30e4d035f4919d96
```

The archive uses the ZIB Academic License. It remains an external benchmark dependency; its sources are not vendored into SteinerPy.

## Build and run interface

The archive's CMake files define target `scipstp`. Applications are included only with `BUILD_TESTING=ON`, and excluded from the default build. The suite exposes `NO_EXTERNAL_CODE=ON` to disable optional dependencies while retaining SCIP and SoPlex. A minimal release configuration is:

```sh
cmake -S scipoptsuite-8.0.2 -B scip-build \
  -DCMAKE_BUILD_TYPE=Release -DNO_EXTERNAL_CODE=ON \
  -DBUILD_TESTING=ON -DLPS=spx
cmake --build scip-build --target scipstp --parallel 2
```

These are illustrative build commands. The actual build used the same configuration, four compilation jobs, CMake 3.31.6 and AppleClang 21.0.0.21000101 on an Apple M4; no source patches were necessary. [Build metadata](scip-build.json) records the source/library/binary hashes, flags, and native smoke check. Optional external packages were disabled; this qualification applies to all local results. Compilation finished before the timed runs.

The executable accepts `-f instance.gr -s settings.set`. Use a unique explicit `stp/logfile` path for every observation. Candidate settings for a 30-second externally supervised trial are:

```text
limits/time = 28
timing/clocktype = 2
lp/threads = 1
parallel/maxnthreads = 1
stp/countpresoltime = TRUE
stp/logfile = "/absolute/unique/result.stplog"
```

`stp/countpresoltime` is already true by default in this archive: STP subtracts reading/preprocessing time from the solving allowance. Leave `timing/reading` at its default false to avoid charging that time twice. The external wall-clock limit must still cover startup, input reading, preprocessing, solving, and output. Record actual observed wall time and process RSS separately from SCIP's internal timing and allocated-memory statistics.

The ordinary SCIP solution contains variables for the reduced graph. Validate the original-graph solution from `SECTION Finalsolution` in the `.stplog`, whose `E u v` lines use one-based original vertex IDs. Require original edges, all terminals, connectivity, acyclicity, and an independently recomputed objective. Read solver status and primal/dual bounds separately from stdout; a feasible or reference-optimal tree alone is not proof that the solver certified optimality. A forcibly terminated process without a complete certificate must remain unvalidated. [Official solution-output instructions](https://www.scipopt.org/doc-8.0.1/html/STP_READWRITE.php).

## What the architecture comparison suggests

SCIP-Jack combines directed Steiner-cut separation with specialized maximum flow, primal heuristics, propagators, branching rules, reductions, decomposition and fixed-parameter subproblem solvers. These are integrated into SCIP's search through its plugin interfaces. [Algorithm overview](https://arxiv.org/pdf/2303.07101), [implementation component inventory](https://scipopt.org/scip/doc-8.0.0/html/STP_MAIN.php).

SteinerPy already has directed cut generation: `mathematical_model.py:build_model` creates the classic directed model without explicit flow variables; `run_model` performs LP separation followed by iterative integer solves, while the Gurobi path uses callbacks. Its separator includes SciPy maximum flow, cached sparse data, back/nested cuts, and reachability checks. It also has graph reductions, dual ascent and few-terminal dynamic programming. Consequently, the distinction is not simply “cuts versus flows,” nor can it be attributed solely to C versus Python. Flow constraints occur in particular feature/composition paths, which must be compared separately.

The likely research opportunity is stronger coordination of existing reductions, incumbent generation and separation inside the search, together with compact graph storage. This is a hypothesis from the implementation structures, not a result demonstrated by the chart. Attribute any local gap using phase timings, reduction ratios, bounds and certificate quality before choosing another optimization. PACE classic-STP cases also cannot demonstrate the benefit of the prize-collecting subtree-pruning change: that requires separate PCSTP cases.

## Measured stage evidence from the local runs

The completed experiment contains 12 selected instances, each run twice with the native comparator. The repetitions agree on objective and the stage categories below. They are repeated measurements of 12 instances, not 24 independent instances, and do not estimate the full PACE distribution.

| Observed native outcome | Unique instances | Observations | Cases |
| --- | ---: | ---: | --- |
| Graph vanished in preprocessing; optimum proved with zero search nodes | 7 | 14 | T1/001, T1/052, T1/101, T1/197, T2/001, T2/014, T3/009 |
| Reduced graph solved explicitly by DP; optimum proved at the root | 2 | 4 | T2/037, T3/001 |
| Native time limit at the root; validated incumbent, no optimum proof | 2 | 4 | T2/197, T3/119 |
| External wall timeout without a complete certificate | 1 | 2 | T3/199 |

SCIP-Jack therefore proved 9/12 selected instances and returned validated trees for 11/12. The 22 complete native certificates match the stored original-edge lists; stdout primal/dual bounds and optimal statuses agree with the result rows. For the two killed runs there is no completed native time or proof to report. Their last flushed stdout concerns input terminals; this does not establish precisely where native execution spent the time.

The archive's `probdata_stp.c:presolveStp` calls `reduce_exec` and then `graph_pack` before `createModel`. Consequently, the “graph vanished” message establishes completion in the native graph-preprocessing pipeline, before the SCIP search model. It does not isolate a particular reduction rule, heuristic or subproblem technique. No ablation was performed.

Three examples explain the observed differences more concretely. Times below are two-run medians; **native time** measures the native child process, while **end-to-end time** also includes the Python benchmark wrapper and independent certificate validation.

| Case | Native graph processing | Native time | SCIP-Jack end-to-end | SteinerPy main exact end-to-end |
| --- | --- | ---: | ---: | ---: |
| T1/052 | 2,500 nodes / 62,500 edges → graph vanished | 0.100 s | 0.335 s | 23.274 s, proved optimum |
| T2/037 | 1,172 nodes / 1,627 edges / 500 terminals → 32 / 47 / 17, then DP | 0.080 s | 0.272 s | 8.747 s, proved optimum |
| T3/001 | 6,405 nodes / 10,454 edges / 16 terminals → 2,281 / 3,981 / 9, then DP | 0.407 s | 0.604 s | 30-second timeout in both runs |

Edge counts in this table are **undirected edges**; native stdout reports twice as many directed arcs. On T1/052, SteinerPy's recorded preprocessing retains 2,500 nodes and 23,171 edges, while both solvers eventually prove objective 25. On T3/001, SteinerPy retains 5,576 nodes and 9,617 edges. The native log explicitly confirms DP on the nine-terminal remainder. SteinerPy's own DP eligibility uses its reduced graph and reduced terminal groups; the run artifact does not record its reduced terminal count, so this evidence does not establish a specific dispatch-threshold defect.

The two root-limited cases show why reductions alone are not a complete explanation or solution:

- **T2/197:** native preprocessing reduces 6,128 nodes / 15,264 edges / 200 terminals to 5,290 / 12,119 / 168. Both runs return 111,079, versus the known optimum 111,005 (0.0667% objective excess). In repetition 1, 66,943 root LP iterations and 17 found solutions are reported; the final incumbent comes from the `rec` heuristic. Native median time is 28.071 seconds, end-to-end 28.305 seconds. This is substantial root processing without branching beyond the root.
- **T3/119:** the native graph remains 1,081 nodes / 3,174 edges / 552 terminals. Both runs return 694, versus known optimum 689; repetition 1 reports 171,958 root LP iterations and a final incumbent from `slackprune`. Native median time is 28.019 seconds, end-to-end 28.329 seconds. **SteinerPy's exact HiGHS path returns the better objective 691 in both repetitions**, at a median 28.224 seconds, also without a proof. Thus the local comparison does not show SCIP-Jack winning every case or every metric.

The strongest supported development direction is to investigate how stronger preprocessing exposes small exact subproblems, while retaining good incumbent generation on graphs that resist reduction. These observations prioritize subsequent profiling and ablation; they do not justify copying an entire solver architecture or attributing a speed ratio to one component.
