# Warm starts for station-aware routing

With 1,000 buildings and a one-second solver limit, **all six cold solves
ended without a tree**. All ten warm solves returned the validated input tree
without a proof. Reusing the previous result gave SteinerPy a feasible tree in
a median 7 ms. Generating and mapping a fresh RSPH tree took 2.77 s by itself.

The [per-solve CSV](results.csv) gives initial and final routing weights, gaps,
times in seconds and fallback outcomes. These are single runs on four synthetic
towns with one seed. Timings include problem construction, so the solver limit
can be shorter than elapsed time.

| Buildings | Limit (s) | Start | Runs | Median first (s) | Median total (s) | Missing | Retained |
|---:|---:|---|---:|---:|---:|---:|---:|
| 100 | 1 | Cold | 5 | 0.244 | 0.244 | 0 | 0 |
| 100 | 1 | RSPH | 5 | 0.028 | 0.268 | 0 | 0 |
| 100 | 1 | Previous | 3 | 0.00084 | 0.237 | 0 | 0 |
| 100 | 60 | Cold | 5 | 0.242 | 0.242 | 0 | 0 |
| 100 | 60 | RSPH | 5 | 0.028 | 0.274 | 0 | 0 |
| 100 | 60 | Previous | 3 | 0.00081 | 0.243 | 0 | 0 |
| 1,000 | 1 | Cold | 6 | — | 1.380 | 6 | 0 |
| 1,000 | 1 | RSPH | 6 | 2.775 | 4.152 | 0 | 6 |
| 1,000 | 1 | Previous | 4 | 0.007 | 1.386 | 0 | 4 |
| 1,000 | 60 | Cold | 6 | 5.326 | 5.326 | 0 | 0 |
| 1,000 | 60 | RSPH | 6 | 2.775 | 7.892 | 0 | 0 |
| 1,000 | 60 | Previous | 4 | 0.0067 | 5.303 | 0 | 0 |

All 29 routing solves at 60 seconds matched their corresponding cold
objectives, with reported gaps below 1e-12. Starts made feasible trees
available earlier, with little change to time spent solving. Computing a
fresh RSPH tree increased median total runtime.

On the steep 1,000-building town's first round, the one-second RSPH run
returned its input cost of 392,254.01. Both 60-second solves improved it to
345,172.66. On the steep 100-building town's second round the previous tree
cost 6,714.20 after reweighting, up from 4,114.20. All three arms improved
that to 5,160.45 within the one-second limit.

## What was measured

- The [pysewer station loop](https://github.com/ddspot/pysewer/blob/c3c93b63dd2a4ee17c0a7ecece6ef5a1b34488c5/pysewer/optimization.py)
  ran up to three rounds using RSPH and default station penalties. The small
  flat town stopped after two. We replayed the same graphs and weights for
  each arm, reversing downstream arcs and attaching pysewer's virtual root.
  The first RSPH-warmed solve initialized each reuse chain. Further rounds
  used the preceding result of that chain. Each tree was checked for directed
  reachability and repriced on its own round's graph.
- First and total time both include `prep_s`, the cost of generating and
  mapping RSPH, measured once per snapshot. Previous results were already
  available. First time ends when SteinerPy validates a warm start or returns
  a cold solution. Total time ends at solver return. Shared GIS setup, hydraulic
  design and independent result checks are excluded.
- Missing means SteinerPy returned no tree, so an external router would need
  to fall back. Retained means SteinerPy returned its checked start because
  the cut loop failed to produce a valid tree of equal or lower cost.
  `inf` indicates an unknown gap. Blank results mean no feasible solution was
  returned.

The [runner](../../benchmark_warm_start.py) also checks cold and path-started
solves on a 23-node graph. Both runs reported zero gaps and identical objectives
for undirected (33), directed (33), edge-budget (7 terminals), group (9),
prize-collecting (33) and node-weighted (5) problems. Formulations can differ
when a start is supplied. The prize case took 1.02 s warm and 0.03 s cold.

## Reproduce

Measured on macOS 26.6.2 arm64 with Python 3.13.4, one HiGHS thread and the
portable cut implementation. Run from the SteinerPy checkout. The six small
cases also run without pysewer by omitting the case paths.

```sh
work=$(mktemp -d)
git clone https://github.com/ddspot/pysewer.git "$work/pysewer"
git -C "$work/pysewer" checkout c3c93b63dd2a4ee17c0a7ecece6ef5a1b34488c5
uv venv --python 3.13 "$work/env"
python="$work/env/bin/python"
uv pip install --python "$python" "$work/pysewer" highspy==1.12.0 \
  networkx==3.6.1 scipy==1.18.0 numpy==2.3.5
scripts="$work/pysewer/benchmarks/scripts"
"$python" "$scripts/synthetic_cases.py" --out "$work/cases" \
  --families grid --terrains flat pockets --sizes 100 1000 --seeds 0
PYTHONPATH="$scripts" STEINERPY_SEP_THREADS=1 "$python" \
  -m benchmarks.benchmark_warm_start "$work"/cases/*/case.yaml \
  --output "$work/results.csv"
```
