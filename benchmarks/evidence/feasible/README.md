# First-feasible solve measurements

Measured on 2026-12-27 against implementation `d938f60ca69de2790409d43f44f32ea123b4b387`. This compares `exact=True` with `exact=False` on the same implementation; main did not support first-feasible mode for these constrained cases. It does not claim that default exact solving becomes faster.

One warmup and three timed repetitions per fixture/mode, HiGHS with one thread and a 10-second solve limit. Runs were serial, alternating mode order by seed. The timer includes deterministic fixture creation, problem construction, model construction, solve and reconstruction. Checks outside the timer verify original edges, connectivity, mandatory terminals or group coverage, degree/node-budget constraints and recomputed objectives.

All exact runs proved optimal. First-feasible mode improves latency on several degree, node-cost and retrieval cases, but not every case. The four group cases were essentially unchanged. One degree case was roughly 1.8× slower and had a worse objective. The largest observed speedup was about 4.0×; this is a small synthetic workload suite, not a guarantee. A retrieval case returns relevance 23 instead of the optimal 69: first-feasible is a deliberate latency/quality option, not an approximation-quality promise. Unproven results carry a nonzero/infinite gap.

## Paired median wall times and objective quality

Costs are minimized for degree/groups/node-cost cases; relevance is maximized for retrieval. The raw JSON retains every sample and gap.

| Kind | Nodes | Seed | Exact (s) | First feasible (s) | Speedup | Exact objective | First feasible objective |
|---|---:|---:|---:|---:|---:|---:|---:|
| degree | 18 | 7 | 0.05081 | 0.09186 | 0.55× | 47 | 75 |
| degree | 18 | 19 | 0.02856 | 0.02958 | 0.97× | 21 | 21 |
| degree | 30 | 7 | 0.23128 | 0.09345 | 2.47× | 57 | 73 |
| degree | 30 | 19 | 0.09751 | 0.07225 | 1.35× | 45 | 53 |
| groups | 18 | 7 | 0.05645 | 0.05714 | 0.99× | 13 | 13 |
| groups | 18 | 19 | 0.06175 | 0.06206 | 1.00× | 12 | 12 |
| groups | 30 | 7 | 0.15445 | 0.15388 | 1.00× | 19 | 19 |
| groups | 30 | 19 | 0.14340 | 0.14499 | 0.99× | 20 | 20 |
| node_costs | 18 | 7 | 0.25940 | 0.09181 | 2.83× | 85 | 91 |
| node_costs | 18 | 19 | 0.04607 | 0.04644 | 0.99× | 47 | 47 |
| node_costs | 30 | 7 | 1.16723 | 0.29302 | 3.98× | 116 | 129 |
| node_costs | 30 | 19 | 0.27290 | 0.13601 | 2.01× | 97 | 126 |
| retrieval | 18 | 7 | 0.01234 | 0.00885 | 1.39× | 61 | 59 |
| retrieval | 18 | 19 | 0.03683 | 0.01504 | 2.45× | 69 | 23 |
| retrieval | 30 | 7 | 0.03308 | 0.03355 | 0.99× | 104 | 104 |
| retrieval | 30 | 19 | 0.05116 | 0.04932 | 1.04× | 127 | 126 |

## Reproduce

```sh
python benchmarks/benchmark_feasible.py --output /tmp/feasible-timings.json
```

Defaults reproduce these sizes/seeds, repetitions and solve limit. Adjacent `timings.json` contains Python, NetworkX, HiGHS and OS metadata. Gurobi is covered by correctness tests but was not performance-benchmarked here. Hop, directed and terminal-leaf variants have correctness coverage but no latency claim from this suite.
