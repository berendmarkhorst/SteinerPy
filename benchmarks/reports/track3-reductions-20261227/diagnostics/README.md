# Track 3 constructor diagnostics

The local degree-three bottleneck fallback activates on Track3/001 and /009, but
leaves the weighted reduced graphs of /002–008 identical. This is a supplemental
engineering screen, not a held-out sample, solver comparison, or runtime result.
It motivated the separate two-instance matched solve supplement; the originally
proposed 40-worker primary solve matrix was not executed after nonactivation.
An initial region-MST screen omitted the implementation's positive-cost guard:
its 30 reported /009 candidates are ungated algebraic comparisons, **not
applicable reduction certificates**. The correction below supersedes that
interpretation while preserving the original data.

## What was measured

These fresh-process, serial diagnostics call `SteinerProblem(..., preprocess=True,
dual_ascent=False)` without solving. Each worker has an external 15-second wall
cap, including startup/imports; there is no RSS guard or memory measurement in
these scripts. Thread/reduction/ascent/BLAS controls are set to one and
`PYTHONHASHSEED=0`. Other inherited environment variables were not captured or
cleared. Timings are single observations with observational wrappers, not paired
performance estimates.

`structure` covers /001–009 and /119; /199 has **original-graph structure only**.
`local` runs the NTD3 candidate on /001–009. `bounds` runs the baseline, then
evaluates ungated region-MST node comparisons and four-nearest-terminal
certificates on its final core. `optional-da` enables the already available
`da_reduce=True` on /002–008 and checkpoints before entering that routine.
`bound_based=True` is already part of ordinary preprocessing; it was not a new
optional setting in this screen.

## Local NTD3 activation

Counts below are vertices / edges / terminals after the entire constructor.
The last column counts removals by the new degree-three fallback itself; later
structural contractions can remove additional vertices.

| Track 3 | Baseline core | NTD3 core | Fallback removals |
|---|---:|---:|---:|
| 001 | 5,576 / 9,617 / 11 | 5,560 / 9,591 / 11 | 11 |
| 002 | 7,993 / 14,724 / 16 | 7,993 / 14,724 / 16 | 0 |
| 003 | 7,999 / 14,724 / 24 | 7,999 / 14,724 / 24 | 0 |
| 004 | 19,076 / 35,623 / 24 | 19,076 / 35,623 / 24 | 0 |
| 005 | 8,007 / 14,738 / 30 | 8,007 / 14,738 / 30 | 0 |
| 006 | 19,081 / 35,625 / 31 | 19,081 / 35,625 / 31 | 0 |
| 007 | 38,274 / 71,500 / 34 | 38,274 / 71,500 / 34 | 0 |
| 008 | 8,011 / 14,739 / 36 | 8,011 / 14,739 / 36 | 0 |
| 009 | 1,796 / 2,744 / 33 | 1,730 / 2,647 / 32 | 30 |

On /001, fixed cost stays 25 and 11 fallback removals trigger a total reduction
of 16 vertices. On /009, 30 fallback removals trigger a total reduction of 66
vertices, and fixed cost changes from 10,760,632 to 10,766,302 as an additional
terminal is contracted. Fixed cost is an accounting offset, not a solution
improvement. No objective or optimality result follows from these constructor
screens. /002–008 have exactly equal ordered weighted-edge hashes in the two
runs, as well as equal terminal counts and fixed costs.

The baseline /002–008 cores have only degree-three/four nonterminals, almost all
terminals have degree two, and no residual local NTD3 certificate fires. /119 is
a different obstruction: all 529 nonterminals have degree six and all costs are
one, so the existing degree-at-most-four replacement rule is inapplicable.
/199 has 17,795 terminals and 450 nonterminals, again with unit edge costs; these
are original counts, not a completed reduction result. Full degree/weight
histograms are in `results/structure-results.json`.

## Bounds that did not justify broadening the implementation

**Correction: the frozen screen omitted the positive-cost guard.** The original
/009 graph and final core contain a zero-cost edge `(1459, 2184)`. The implemented helper
therefore returns zero and retains the old radii bound, whereas this exploratory
script computes an ungated R of 3,198,856 and counts 30 node comparisons above
the upper bound. Those 30 are not applicable certificates under the candidate's
chosen proof scope. Historical JSON field names such as `new_node_certificates`
must be read with this correction; the raw results remain unchanged.

This explains why the later matched BND /009 runs return identical node/edge
certificate counts in all five rounds and the same final graph hash. A separate
constructor-only check disabled the 1% progress stop in both arms: both made
eight BND calls and finished at the same 1,792 vertices / 2,738 edges / 33
terminals, again with identical certificates and graph hash. Extra rounds did
not expose an advantage, and the stopping rule is not the demonstrated cause.
See the parent report for those observations and the
[guard verification](../positive-gate/result.json).

The region-MST diagnostic uses boundary weight
`c(u,v) + min(d1(u), d1(v))`, and considers only the node lower bound
`d1(v) + d2(v) + max(radii_R, region_MST_cost - largest_MST_edge)`.
The chosen proof and implementation require strictly positive costs; this
condition was not checked by the exploratory script. See Vahdati Daneshmand's thesis,
[Lemma 45 and the following paragraph, p. 81](https://d-nb.info/970511787/34#page=81).
The ordinary terminal-distance MST is not this lower bound. Counts use the
baseline's residual graph and feasible SPH upper bound, excluding fixed cost.
The diagnostic does not apply deletions or measure a cascade.

| Track 3 | Radii R | Ungated region-MST R | Additional ungated node comparisons > UB | Extra four-label SD edge certificates | Local NTD3 candidates, two → four labels |
|---|---:|---:|---:|---:|---:|
| 001 | 290 | 870 | 0 | 0 | 11 → 11 |
| 002 | 5,373 | 7,174 | 0 | 0 | 0 → 0 |
| 003 | 7,364 | 9,407 | 0 | 0 | 0 → 0 |
| 004 | 9,859 | 11,980 | 0 | 0 | 0 → 0 |
| 005 | 7,923 | 11,592 | 0 | 0 | 0 → 0 |
| 006 | 10,715 | 14,270 | 0 | 0 | 0 → 0 |
| 007 | 17,134 | 23,962 | 0 | 0 | 0 → 0 |
| 008 | 8,988 | 11,141 | 0 | 0 | 0 → 0 |
| 009 | 2,313,793 | 3,198,856 | 30 | 0 | 28 → 29 |

The formula increases R on every case but yields additional threshold comparisons
only on /009, where the candidate's guard disallows its use. This screen therefore
does not establish any applicable extra BND deletion. The four-label search adds no special-distance
edge certificate anywhere in /001–009, and only one additional local NTD3
candidate on /009. These data do not support paying the extra label storage and
search cost across the resistant /002–008 pool. They do not prove these rules
useless on other instances.

## Optional dual-ascent preprocessing

All seven `da_reduce=True` workers reached optional dual-ascent reduction and
were externally terminated after 15 seconds. The checkpoints below describe
ordinary preprocessing **before** optional DA; no returned DA graph or completed
contraction gain was obtained. This does not establish that DA would never help
with a larger budget.

| Track 3 | Pre-DA seconds | Pre-DA vertices / edges / terminals | Outer elapsed seconds |
|---|---:|---:|---:|
| 002 | 0.250 | 7,993 / 14,724 / 16 | 15.007 |
| 003 | 0.270 | 7,999 / 14,724 / 24 | 15.006 |
| 004 | 0.621 | 19,076 / 35,623 / 24 | 15.006 |
| 005 | 0.267 | 8,007 / 14,738 / 30 | 15.005 |
| 006 | 0.665 | 19,081 / 35,625 / 31 | 15.006 |
| 007 | 1.452 | 38,274 / 71,500 / 34 | 15.007 |
| 008 | 0.259 | 8,011 / 14,739 / 36 | 15.006 |

The raw checkpoints also record a simple cheapest-versus-second-cheapest
terminal-edge profit count. This was an exploratory profit-candidate inventory,
not an implemented reduction or a measured speedup.

## Next research priority

The next targeted experiment is a bounded, source-aware implied special-distance
reduction for /002–008. Those cores expose positive local profit candidates at
16–36 nonterminals, yet the existing local bottleneck tests do not activate. The
current profit-guided heuristic does not turn these values into certified edge
or node deletions. For the paper's positive-cost graph Steiner-tree setting, a
profit must come from an incident terminal edge outside the witness walk; a
scalar discounted path cost is not automatically a valid implied-distance upper
bound. Retaining sources and checking the required walk/subwalk costs is
necessary. This is a proposed direction, not an implementation or demonstrated
gain. The primary reference is Rehfeldt and Koch,
[*Implications, conflicts, and reductions for Steiner trees* (2023), §2.2,
Theorem 2 and §2.3](https://link.springer.com/article/10.1007/s10107-021-01757-5).

Literature freshness check, 27 December 2026: the [SCIP-Jack project](https://scipjack.zib.de/)
announces version 2.2, released 3 May 2026, with Python/NetworkX and C++ interfaces;
its download is available on request. The site still recommends the 2023 paper
for the graph Steiner-tree problem. Its claimed improvement on instances taking
over ten seconds is a project statement, not a local measurement. We have not
run 2.2, requested it, or contacted its authors; the earlier local SCIP-Jack 2.0
comparison does not measure the current release.

## Provenance and interpretation limits

- Baseline: `99a14a48d1bf883db48d8945c8084425053b6021`.
- NTD3 source: `7ea26c5945ac556aaddb9051cbef88308747ed83`. The measured reducer
  SHA256 matches this later committed source exactly; its recorded hash is
  `71a6a9111ff8dfbd1b6179452ce49ec25d2eccba8b2ccaa8baebc422db5aebe7`.
- Baseline reducer SHA256:
  `ce7c4ce8865c7edd4c147732eb331e6882ad6feac788bf06746c7149051532e4`.
- `provenance.json` records every input hash, original script/result hash, and
  source-file hashes checked retrospectively against both commits. Original
  observations did not capture a full source/environment manifest. The same
  global Python installation reports Python 3.13.4, NetworkX 3.5, NumPy 2.4.2,
  SciPy 1.17.0, HiGHS 1.12.0, and psutil 7.0.0 on macOS arm64.
- Frozen scripts and raw JSON are preserved byte-for-byte, including historical
  scratch paths. They contain no home-directory paths. `source_path` is
  historical; use the commit/hash mapping rather than expecting it to exist.
- `structure.preprocess_seconds` excludes parsing; `local`/`bounds` fields with
  that name include parsing. None includes interpreter/import time, whereas the
  external 15-second cap does. Do not compare these fields as a runtime benchmark.
- Pass `nodes_removed`/`edges_removed` count mutations *inside that function*.
  Functions returning deletion proposals instead have zero mutations until the
  caller applies them; `nonempty` records returned proposals, not their count.
  Negative edge deltas are possible when pseudo-elimination adds replacement
  edges. Completed-call counters do not describe an interrupted call's full work.
- The weighted graph hash preserves edge iteration order and orientation. Equal
  hashes are exact ordered-edge equality here; unequal hashes alone would not
  prove nonisomorphic graphs. Isolated vertices and terminals are counted
  separately, not included in that edge hash.

An earlier in-process alarm on /199 was swallowed by an existing broad exception
handler. Its script and result are deliberately **excluded** from this package.
Use the separately published [external-process T3/199 probe](../probe199/result.json)
in the parent NTD3 report: it kills and reaps the worker at the wall deadline and
reports completed shortest-path calls only. No successful /199 constructor timing
is claimed here.

## Reproduction

Use separate clean Git checkouts at the two commits above. Put the original
Track3 files /001–009, /119 and /199 from dataset commit
`4df73cea9c311faea7d03e6d6bffa8733c34a1aa` in one input directory. Input hashes are
checked before execution; input graphs are not bundled. Install the package and
test dependencies in a Python environment, then use the same interpreter for
all stages. Run one stage at a time without competing solver/test/build work:

```sh
python reproduce.py structure --baseline /path/to/main99 --candidate /path/to/ntd3 --inputs /path/to/Track3 --output /path/to/reproduction/structure
python reproduce.py local --baseline /path/to/main99 --candidate /path/to/ntd3 --inputs /path/to/Track3 --output /path/to/reproduction/local
python reproduce.py bounds --baseline /path/to/main99 --candidate /path/to/ntd3 --inputs /path/to/Track3 --output /path/to/reproduction/bounds
python reproduce.py optional-da --baseline /path/to/main99 --candidate /path/to/ntd3 --inputs /path/to/Track3 --output /path/to/reproduction/optional-da
```

The portability adapter verifies the recorded inputs and retrospectively pinned
source files, then writes a relocated copy of the original script outside this
artifact. Only source/input paths and the explicit structure input list change;
`relocation.json` records original/effective hashes and the command. New rows
therefore record the relocated script hash. Add `--prepare-only` to inspect the
copy without launching a constructor. Output checkpoints and results stay in
that chosen output directory; the published original results remain untouched.
The adapter was syntax-checked and its preparation mode checked without running
additional solver or constructor work.
