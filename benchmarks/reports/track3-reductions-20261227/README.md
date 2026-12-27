# Track 3 reductions: local evidence, 27 December 2026

Neither candidate demonstrates an additional solved hard instance here. NTD3 compresses two cores, with lower observed RSS on unsolved T3/009; BND adds no applied deletions on T3/009. These are targeted engineering checks, not a representative PACE ranking or merge recommendation.

## Matched exact results

Each cell lists repetition 1 / repetition 2. RSS is MiB; wall time includes the entire fresh worker. “No incumbent” is the solver's explicit internal failure to return a connectivity-valid tree, not an external timeout. Those rows have no objective or inferred gap.

| Separate suite | Arm | Reduced nodes/edges/terminals | Fixed cost | Wall seconds | Peak RSS | Result, both repetitions |
|---|---|---:|---:|---:|---:|---|
| NTD3, T3/001, equal DP11 | baseline | 5576/9617/11 | 25 | 1.576 / 1.520 | 141.92 / 142.06 | proved 2256 |
| NTD3, T3/001, equal DP11 | NTD3 | 5560/9591/11 | 25 | 1.567 / 1.509 | 142.17 / 141.86 | proved 2256 |
| NTD3, T3/009, equal DP10 | baseline | 1796/2744/33 | 10760632 | 28.982 / 28.802 | 783.94 / 764.19 | no incumbent |
| NTD3, T3/009, equal DP10 | NTD3 | 1730/2647/32 | 10766302 | 29.371 / 29.370 | 739.86 / 741.64 | no incumbent |
| BND, T3/009, equal DP10 | baseline | 1796/2744/33 | 10760632 | 28.868 / 28.865 | 765.36 / 761.89 | no incumbent |
| BND, T3/009, equal DP10 | BND | 1796/2744/33 | 10760632 | 28.810 / 28.794 | 756.75 / 756.17 | no incumbent |

All four T3/001 certificates independently pass original-edge existence, uniqueness, nonnegative cost, terminal coverage, tree/connectivity and objective checks. The solver reports optimality at zero gap; matching the published optimum is recorded separately. DP actually ran only on T3/001. Its small timing differences do not support a speedup claim.

## Scope and controls

Measured source commits are baseline `99a14a48d1bf883db48d8945c8084425053b6021`, NTD3 `7ea26c5945ac556aaddb9051cbef88308747ed83`, and BND `0c223bffa2d28a8f92e0c6da60394c1c89df77c6`. Both candidates independently derive from that baseline. PR #122 is excluded; DP ceilings are equal within each pair.

The original ten-case/40-observation plan in [selection.json](selection.json) was **not executed**: NTD3 did not change T3/002–008 reduced weighted graphs. The two supplement manifests were frozen before their timings; T3/009 was selected after structural screening. The screen's 30 algebraic candidates on T3/009 ignored BND's positive-cost guard: [the verified original zero-cost edge](positive-gate/result.json) remains in the core, so the implemented bound correctly falls back. They are not actual deletions.

Six additional constructor-only T3/007 observations retain identical 38274/71500/34 cores. Constructor seconds were baseline 1.380/1.511, NTD3 1.474/1.449, BND 1.450/1.399. The ranges overlap; unchanged graphs do not imply zero overhead. A separate T3/009 diagnostic disabled the 1% progress stop in **both** arms, retaining the ten-round cap. Both made eight BND calls and finished at the identical 1792/2738/33 core; all per-call upper bounds, radii sums and deletion counts matched. No extra exact solves used this changed schedule.

Every measured worker ran serially: 30 s external total-wall cap, 4 GiB sampled direct-worker RSS guard, 50 ms polling, one solver/BLAS/reducer/ascent worker, seed 0. RSS includes final `ru_maxrss` where available; macOS has no hard address-space limit here. Observational wrappers add overhead and completed-call counters are partial if interrupted. Hardware: Apple M4, 16 GiB; Python 3.13.4, NetworkX 3.5, HiGHS 1.12.0; complete versions/hashes are in [results.json.gz](results.json.gz).

## The larger preprocessing bottleneck

The valid [external T3/199 probe](probe199/result.json) was killed/reaped at 15.030 s, 152.55 MiB sampled RSS. `_sph_upper_bound` began at 0.531 s; at least 7,900 completed NetworkX shortest-path calls consumed 13.868 s. The constructor did not finish. An earlier in-process-alarm trace is not completion evidence.

A [separate bound screen](noop199.json), stopped before SPH, found maximum node/edge lower bounds 17,795 versus proven global q-region-MST lower bound 17,794. Thus the proposed sufficient no-op guard does **not** apply. The existing terminal-metric MST sum 35,588 is a cheap valid upper bound, potentially weaker than the expanded heuristic tree. Reusing its witness paths would avoid repeated searches but requires separate implementation and quality validation; no such change is measured here.

## Reproduction and audit

Supply clean source checkouts at the commits above and official PACE inputs from dataset commit `4df73cea9c311faea7d03e6d6bffa8733c34a1aa`: `Track3/instance{001,007,009,199}.gr` plus `track3.csv`. Input/reference hashes are checked. Use the recorded dependency versions, idle local hardware and a fresh output directory:

```sh
PYTHONDONTWRITEBYTECODE=1 python3 reproduce.py --baseline BASE --ntd3 NTD3 --bnd BND --inputs DATA --output RUN
PYTHONDONTWRITEBYTECODE=1 python3 audit.py --checkout BASE --inputs DATA
```

The bundle preserves 12 exact rows, six overhead rows, two changed-schedule rows, worker outputs, full accepted certificates and source/driver identities. The T3/199 probes remain separate. The original ad-hoc T3/199 source is preserved byte-for-byte; its reproduction wrapper relocates only three scratch paths. [Constructor diagnostics](diagnostics/README.md) provide the broader structural screen. These experiments do not establish benefit on unsolved T3/002–008, prize-collecting problems, other backends or Snellius.
