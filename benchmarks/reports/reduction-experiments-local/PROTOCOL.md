# Local reduction experiment protocol

Four independent arms start from main `94993eb`: unchanged baseline, opt-in
DP-aware reduction scheduling, terminal-MST BND upper bound reuse, and opt-in
zero-cost contraction. The same eight targeted PACE instances from the previous
engineering comparison are used; they are not a representative random sample.

Each arm runs twice per case in fresh processes, serially. The first repetition
uses baseline / dpaware / bndmst / zerocost; the second reverses that order.
All use one solver, BLAS, reducer and ascent worker; Python hash seed zero;
preprocessing on, constructor dual ascent off, decomposition off; exact HiGHS
with the production DP ceiling (11). The new options are explicitly recorded
in each request and source identity. No combination arm is scored here.

The external watchdog counts the entire worker, including imports, input
loading, preprocessing, solving and original-edge validation, and kills at
30 seconds. The API allowance is at most 25 seconds and otherwise the remaining
pipeline allowance minus a two-second reserve. DP and model construction can
ignore internal limits; the external watchdog is authoritative. RSS is sampled
every 50 milliseconds with a 4 GiB kill guard, supplemented by final ru_maxrss
when available. On macOS this is not a hard address-space reservation.

All arms share the same isolated NetworkX 3.6.1 wheel (hash checked against the
repository lockfile) and the same installed Python/NumPy/SciPy/HiGHS versions.
Source commits, source file hashes, driver and selection hashes, dependency
versions, official instance and reference-table hashes are recorded. The other
installed dependencies are shared, not freshly recreated from the full lockfile.

Instrumentation records constructor completion, reduced graph dimensions and
zero-edge count, DP entry/completion, API allowance, and BND calls and duration.
This differs from older comparisons; only this fresh matched matrix is used
for performance ratios. Proof, reference optimum match, and original-edge
feasibility are recorded separately. Failed observations carry no scored
objective or solution certificate. Report successful solve-time ratios only
where both compared arms succeed in both repetitions; retain failures as
failures rather than treating quicker termination as a speedup.

All accepted returned trees will also be independently checked from original
input edges by an audit that does not invoke SteinerPy or NetworkX.
