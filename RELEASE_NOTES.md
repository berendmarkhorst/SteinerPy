# SteinerPy v1.2.0 – Network design constraints and alternative solutions

You can now compare network designs within a cost tolerance and specify how
many edges must differ between every pair. For example, to find up to five
designs within 5% of the minimum cost, including the optimum, use

```python
pool = problem.get_alternative_solutions(
    limit=5, relative_gap=0.05, min_edge_difference=3,
)
```

The method supports construction-cost minimisation. It returns a greedy
collection of minimal designs, so it may find fewer than five.

## More ways to model a network

- Set upper limits and minimum quotas on NetworkX attributes with
  `edge_limits` and `node_limits`. You can cap excavation length while
  requiring a minimum population served.
- Set degree bounds for individual junctions with `degree_limits`.
- Use `mandatory_edges` for required connections and `dependencies` for
  conditional selections. The solver preserves cycles when necessary.

This release also expands feasible solving with `exact=False`, improves
graph reductions and solver performance, and extends Python support through
3.15.

[Install from PyPI](https://pypi.org/project/steinerpy/1.2.0/) ·
[Full changelog](https://github.com/berendmarkhorst/SteinerPy/compare/v1.1.0...v1.2.0)
