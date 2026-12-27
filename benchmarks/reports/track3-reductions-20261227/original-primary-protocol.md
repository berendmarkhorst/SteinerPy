# Local Track 3 reduction comparison — predeclared protocol

The primary cases and solver settings were selected before a new reduction
candidate existed. This is a targeted engineering check, not a random PACE
sample or a solver ranking. Existing completed campaigns remain unchanged.

## Fixed primary sample

Use all Track 3 instances 001–008, plus Track 1 instance001 (easy reduction to a
singleton) and instance058 (a small nontrivial reduced core with ten terminals).
The first eight retain the motivating instance and the entire previously
screened consecutive Track 3 pool, including cases with no prospective-rule
activation. Every input and official reference CSV hash has been rechecked.
The pinned dataset commit is `4df73cea9c311faea7d03e6d6bffa8733c34a1aa`.
`selection.json` contains exact hashes, bounds and archived constructor sizes.
`local-inputs.json` is a private path map and is not intended for publication.

| Track 3 input | Original vertices / edges / terminals | Previously reduced vertices / edges / terminals | Published optimum |
|---|---:|---:|---:|
| 001 | 6,405 / 10,454 / 16 | 5,576 / 9,617 / 11 | 2,256 |
| 002 | 7,998 / 14,734 / 16 | 7,993 / 14,724 / 16 | 15,076 |
| 003 | 8,007 / 14,743 / 24 | 7,999 / 14,724 / 24 | 17,803 |
| 004 | 19,083 / 35,636 / 24 | 19,076 / 35,623 / 24 | 23,765 |
| 005 | 8,013 / 14,749 / 30 | 8,007 / 14,738 / 30 | 21,757 |
| 006 | 19,091 / 35,644 / 31 | 19,081 / 35,625 / 31 | 27,684 |
| 007 | 38,282 / 71,521 / 34 | 38,274 / 71,500 / 34 | 45,018 |
| 008 | 8,017 / 14,753 / 36 | 8,011 / 14,739 / 36 | 20,678 |

These earlier constructor screens establish input/core structure. They are not
new matched solve outcomes or evidence that a new rule is effective.

## Matched execution

Compare isolated clean main `99a14a48d1bf883db48d8945c8084425053b6021` with a
candidate based on precisely that source. Record the candidate commit, complete
solver-source hashes, diff hash, driver hash, package versions and input hashes
before measurement. No solver files change during a batch. Do not mix in PR122
or another implementation change.

Use the classic exact HiGHS route with `preprocess=True`, `dual_ascent=False`,
`decompose=False` and explicit `STEINERPY_DW_MAX_TERMINALS=10` in **both** arms.
One process handles one observation. Set solver, BLAS, reduction and ascent
workers to one, Python hash/random seeds to zero and disable bytecode output.
Use global Python rather than the cloud-synced virtual environment.

There are 10 cases × two revisions × two repetitions = **40 primary workers**.
Run baseline then candidate in repetition one, candidate then baseline in
repetition two. Do not run any other timing/build/test work concurrently.
Each fresh process has a **30-second total wall budget**, including interpreter
startup, imports, reading, preprocessing, solving, reconstruction and validation.
Sample its RSS every 50 ms, retain final `ru_maxrss` when available, and kill its
process group above **4 GiB sampled RSS** or at the wall deadline. This is a
sampled guard, not a hard address-space limit on macOS.

The maximum primary budget is 20 minutes plus small supervisor overhead. Given
the previous unresolved cases, approximately 14–16 minutes of timeout-dominated
work is plausible; no runtime claim is made before execution.

An optional **separate** diagnostic repeats only Track3/001 at equal explicit
DP ceiling11 in both arms: four workers and at most another two minutes. It
must never be merged into the primary table or described as a reduction-only
speedup if the benefit instead comes from changing DP dispatch. Any additional
activation example, such as Track3/009, requires a separately labeled supplement
and cannot replace a nonactivating primary input.

## Activation gate and observations

Wait for root to select and freeze the candidate and coordinate CPU ownership.
Before all40 timed workers, use bounded constructor diagnostics to verify that
the candidate rule is actually called, changes residual cores, and is plausible
on the targeted Track3 pool. If it does not help, preserve that negative result
and do not silently substitute easier cases or spend the full solve budget.

The measured worker should reuse `benchmarks.pace2018.worker` and its checked
original-edge certificate path. Observational wrappers must leave algorithms
and arguments unchanged. Record constructor duration, original and reduced
vertices/edges/terminals, fixed cost, a canonical reduced graph hash, rule
entered/completed calls and completed-call reductions/time. Record actual DP
entry/completion and effective terminal ceiling. Persist phase checkpoints so
an outer kill identifies startup/construction/solve/validation without claiming
that unfinished checkpoint counters describe all work done before termination.
Any candidate-only wrapper overhead must be disclosed.

## Certificates and statuses

Accept only unique original edges with finite nonnegative costs. Add every
required terminal to the checked graph; verify all terminals are present,
connectivity and tree structure, and independently recompute the objective from
original edge weights. Include any fixed-cost expansion through the solver's
original-edge reconstruction, rather than scoring the residual graph. Retain
full original selected-edge/node certificates. Do not repair invalid outputs
retrospectively or score partial output from a killed worker.

Check finite returned objective and nonnegative/non-NaN gap. An unknown infinite
gap remains unknown. For a finite gap, reconstruct the reported lower bound
using the existing objective-denominator convention and cross-check it against
the published feasible upper bound and returned objective. Preserve solver
status/proof separately from equality with the published optimum; matching an
optimum is not itself a newly returned optimality proof.

Keep internal solver errors/no-incumbent returns distinct from the external
30-second timeout, memory guard and certificate rejection. Report all declared
rows, feasible coverage, solver proofs, reference matches, individual paired
objectives/times and RSS. Faster preprocessing without a better final result is
reported as such; no general speedup follows from one solved case.
