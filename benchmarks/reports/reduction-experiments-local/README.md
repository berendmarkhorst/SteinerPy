# Three isolated reduction experiments

This is a fresh, internally matched local comparison against current main. Each arm uses a separate pinned source commit; the three changes are not stacked. The eight cases are targeted engineering checks, not a random ranking. No historical timing rows are reused.

P denotes an independently validated original-edge tree with solver-reported zero gap; F a valid unproved incumbent; N explicit internal no-incumbent; T the outer watchdog. Independent validation checks the primal tree and its original cost, not a dual proof. Published-reference equality remains separate.

| Arm | Successful trees / runs | Zero-gap reports | Cases successful twice / 8 | Source commit |
|---|---:|---:|---:|---|
| baseline | 12 / 16 | 12 | 6 / 8 | `94993eb3b806a30967cff98b3f60387694b44078` |
| dpaware | 12 / 16 | 12 | 6 / 8 | `c9ff9d7dfe0cb3a75b76648f01fdf6a3364c160b` |
| bndmst | 12 / 16 | 12 | 6 / 8 | `6dd57b920a4b18131e005fc1691c0dff495c25ea` |
| zerocost | 12 / 16 | 12 | 6 / 8 | `112cccb8e5ca22b9c6eb5b2afe454edebe5f20d2` |

## Measured interpretation

All four arms returned validated zero-gap results on the same six cases in both repetitions. All 48 accepted objectives equal the published optima; none of the experiments completed the two remaining cases within the budget.

- **DP-aware scheduling gives the clearest end-to-end gain here.** On T1/052, median wall time falls from 18.224s to 1.580s (11.53×), while the optimum remains 25. Preprocessing falls from 17.078s to 0.363s; DP handles the larger 62500-edge core. Gains elsewhere are smaller, and T1/066 is slightly slower overall despite less preprocessing.
- **BND upper-bound reuse removes the T3/199 preprocessing bottleneck.** That phase falls from 27.870s to 0.580s (48.0×), leaving the full 25s API allowance. Both attempts still reach the 30s watchdog without an accepted incumbent, and RSS is higher in these watchdog-limited attempts. Its cheaper bound can weaken reductions: T1/052 retains 23110 edges versus 22949 in baseline, with no speed gain.
- **Zero-cost contraction activates on T3/009**, shrinking the reduced core from 1796/2744 to 1795/2743 nodes/edges and removing its sole zero edge. Both attempts still end with no incumbent. Observed median RSS falls from 726.6 to 630.4MiB, but this failed-solve, two-repeat result does not establish a general memory or solve-time gain.

These are separate-arm results. Small timing differences and unchanged objectives on this sample do not establish an absence of regressions.

## Whole-worker time and outcome

Cells show median seconds to termination and the two outcomes. Failed-run medians are not times to solution. Ratios in summary.json are provided only when both baseline and arm return validated zero-gap results twice with matching objectives.

| Case | baseline | dpaware | bndmst | zerocost |
|---|---:|---:|---:|---:|
| track1-052 | 18.224s; 2P | 1.580s; 2P | 18.471s; 2P | 18.376s; 2P |
| track1-066 | 0.847s; 2P | 0.923s; 2P | 0.979s; 2P | 0.978s; 2P |
| track1-079 | 1.708s; 2P | 1.597s; 2P | 1.627s; 2P | 1.652s; 2P |
| track2-001 | 1.053s; 2P | 1.057s; 2P | 1.032s; 2P | 1.022s; 2P |
| track2-014 | 4.395s; 2P | 4.366s; 2P | 4.317s; 2P | 4.386s; 2P |
| track3-001 | 1.978s; 2P | 1.847s; 2P | 1.948s; 2P | 1.984s; 2P |
| track3-009 | 27.304s; 2N | 27.118s; 2N | 27.136s; 2N | 27.306s; 2N |
| track3-199 | 30.030s; 2T | 30.030s; 2T | 30.055s; 2T | 30.042s; 2T |

## Phase, memory and reduced-core details

Each phase/RSS value is a median where both repetitions completed that measurement. A dash means no complete pair, not zero work. Dimensions and DP counts show both repetitions when they differ. BND counters record returned certificates from completed calls; they are not automatically distinct applied deletions.

| Case / arm | Preprocess s | API call s | Peak MiB | Reduced n/m/t/zero edges | DP calls |
|---|---:|---:|---:|---|---|
| track1-052 / baseline | 17.078 | 0.265 | 163.80 | 2500/22949/10/0 | [1, 1] |
| track1-052 / dpaware | 0.363 | 0.330 | 166.30 | 2500/62500/10/0 | [1, 1] |
| track1-052 / bndmst | 17.344 | 0.266 | 164.34 | 2500/23110/10/0 | [1, 1] |
| track1-052 / zerocost | 17.231 | 0.267 | 165.11 | 2500/22949/10/0 | [1, 1] |
| track1-066 / baseline | 0.030 | 0.155 | 88.62 | 825/1453/11/0 | [1, 1] |
| track1-066 / dpaware | 0.008 | 0.153 | 87.58 | 830/1462/11/0 | [1, 1] |
| track1-066 / bndmst | 0.026 | 0.153 | 88.34 | 825/1453/11/0 | [1, 1] |
| track1-066 / zerocost | 0.031 | 0.152 | 88.71 | 825/1453/11/0 | [1, 1] |
| track1-079 / baseline | 0.120 | 0.772 | 121.55 | 3850/6884/11/0 | [1, 1] |
| track1-079 / dpaware | 0.037 | 0.771 | 120.10 | 3859/6899/11/0 | [1, 1] |
| track1-079 / bndmst | 0.094 | 0.750 | 120.97 | 3850/6884/11/0 | [1, 1] |
| track1-079 / zerocost | 0.120 | 0.760 | 121.45 | 3850/6884/11/0 | [1, 1] |
| track2-001 / baseline | 0.015 | 0.247 | 88.39 | 65/136/22/0 | [0, 0] |
| track2-001 / dpaware | 0.016 | 0.247 | 88.58 | 65/136/22/0 | [0, 0] |
| track2-001 / bndmst | 0.014 | 0.246 | 88.22 | 65/136/22/0 | [0, 0] |
| track2-001 / zerocost | 0.015 | 0.260 | 88.67 | 65/136/22/0 | [0, 0] |
| track2-014 / baseline | 0.213 | 3.378 | 154.52 | 532/829/245/0 | [0, 0] |
| track2-014 / dpaware | 0.215 | 3.365 | 155.67 | 532/829/245/0 | [0, 0] |
| track2-014 / bndmst | 0.157 | 3.338 | 153.32 | 532/829/245/0 | [0, 0] |
| track2-014 / zerocost | 0.217 | 3.375 | 155.20 | 532/829/245/0 | [0, 0] |
| track3-001 / baseline | 0.152 | 1.020 | 142.16 | 5576/9617/11/0 | [1, 1] |
| track3-001 / dpaware | 0.054 | 1.010 | 140.53 | 5577/9619/11/0 | [1, 1] |
| track3-001 / bndmst | 0.129 | 1.019 | 141.84 | 5576/9617/11/0 | [1, 1] |
| track3-001 / zerocost | 0.154 | 1.036 | 142.21 | 5576/9617/11/0 | [1, 1] |
| track3-009 / baseline | 0.778 | 25.647 | 726.65 | 1796/2744/33/1 | [0, 0] |
| track3-009 / dpaware | 0.743 | 25.442 | 722.68 | 1796/2744/33/1 | [0, 0] |
| track3-009 / bndmst | 0.684 | 25.505 | 721.89 | 1796/2744/33/1 | [0, 0] |
| track3-009 / zerocost | 0.752 | 25.653 | 630.36 | 1795/2743/33/0 | [0, 0] |
| track3-199 / baseline | 27.870 | — | 187.07 | 18245/36038/17795/0 | [0, 0] |
| track3-199 / dpaware | 28.239 | — | 170.20 | 18245/36038/17795/0 | [0, 0] |
| track3-199 / bndmst | 0.580 | — | 248.73 | 18245/36038/17795/0 | [0, 0] |
| track3-199 / zerocost | 28.276 | — | 168.35 | 18245/36038/17795/0 | [0, 0] |

## Protocol and artifacts

Two serial repetitions reverse the four-arm order. Every worker is fresh, with a 25s API solve cap subject to remaining pipeline allowance, 30s outer wall watchdog, 4GiB sampled RSS guard and 50ms polling; final ru_maxrss is retained where available. Solver, BLAS, reduction and ascent workers are one, hash/random seed 0. DP/uninterruptible work still relies on the outer watchdog. Preprocessing is enabled; dual ascent and decomposition are disabled. The production DP ceiling remains 11.

Every row records source identities and shared dependency versions. The NetworkX wheel and all four source commits are pinned; the other installed dependencies are shared and recorded. NetworkX 3.6.1 comes from the same isolated locked wheel in all arms. BND observation wrappers and reduced-zero-edge counting are matched across this matrix, but differ from the earlier 32-row protocol. Treat historical timings descriptively only.

Constructor arguments are recorded in selection.json. The dpaware arm enables dp_aware=True; zerocost enables contract_zero_cost=True; baseline and bndmst use their source defaults. Returned original trees are checked by the independent standard-library GR parser and union-find validator in audit.py. Source files and archive manifests are verified against every declared git commit.

`results.json.gz` SHA256: `e2f5cad671c3505ef6a2f9c033414847d7daacab363bca51b6ffede06bcb1109`. It contains all 64 rows, raw worker outputs, complete accepted edge certificates and source/dependency provenance. `summary.json` retains per-repeat outcomes, phases, resource metrics, reduced hashes/fixed costs and instrumentation; `audit.json` records independent checks. No failed attempt is repaired or assigned an invented incumbent.

Reproduce with the pinned NetworkX wheel, a repository containing all four commits, and the selected official PACE GR files/reference CSVs (see selection.json):

```sh
python3 reproduce.py --repository REPO --wheel networkx-3.6.1-py3-none-any.whl --inputs DATA --output RUN
python3 audit.py --results RUN/final/results.json --selection selection.json --driver measure.py --sources RUN/sources.json --input-map RUN/input-map.json --reference-dir DATA --repository REPO --overlay-manifest RUN/overlay-manifest.json --output RUN/audit.json
```

Separate correctness checks: recorded branch full suites passed 4194 (DP-aware), 4183 (BND), and 4206 (zero-cost) tests, with 26 skips each. The combined checkout passed 4247 tests with 26 skips in both ordinary and single-worker environments. Four additional combined interaction checks passed in 0.75s at commit 981207f8fa2dd6ae035d561b555aea1bc5625c80; its production tree equals the later full-suite commit 8211c370a58dd04ed0d4dfd18a27da7e8122f6ea. The test script and combined-interaction-result.json retain the command/source identity and reported completion excerpt; no separate full log was saved for those four checks. test-log-index.json records full-suite log hashes and retained tails. These compatibility checks are separate from the 64 observations.

The sample does not establish benefits for arbitrary instances, prize-collecting variants or Snellius. Source changes remain separate experiments; these results alone are not a merge decision.
