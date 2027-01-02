"""A single, composition-based entry point for SteinerPy problem variants."""

from ._problem_spec import normalize_problem
from ._problem_dispatch import VARIANTS, build_problem


class Problem:
    """Configure any supported variant without choosing a problem subclass.

    With no ``variant``, infer the implementation from the graph and features.
    ``terminals=[a, b]`` requires a connected tree; nested lists specify forest
    requirements, each connected internally, with sharing allowed. ``groups``
    selects at least one member per group in one connected tree. Tuple node
    labels remain atomic. ``terminal_groups`` is the legacy forest alias.

    Feature combinations accept ``node_prizes`` (minimize edge/node costs plus
    omitted prizes) or signed ``node_weights`` (maximize selected node weights;
    edge/node costs then serve only as budget resources). ``node_budget`` limits
    ``node_costs`` separately from the edge ``budget``. With a reward objective,
    terminal/group requirements stay mandatory unless ``penalty_cost`` makes
    them optional; ``penalty_budget`` limits missed requirements. Without rewards
    or penalties, an edge budget maximizes coverage, then minimizes cost.
    ``partial_terminals`` limits listed terminals/group members to degree one.
    Composed ``preprocess=True`` uses classic reductions for compatible single
    trees; other combinations remove only edges forbidden by resource bounds.
    Enumeration preserves ties and returns distinct inclusion-minimal original
    node/edge selections; its time limit applies per solve, as in the legacy API.

    ``edge_limits`` and ``node_limits`` map resource attributes to upper bounds
    or (lower, upper) pairs. ``degree_limits`` applies the same syntax to
    selected nodes. ``mandatory_edges`` forces edges. ``dependencies`` contains
    (trigger, consequence) pairs tagged ("node", v) or ("edge", (u, v)).

    Existing implementations serve as composed strategies, retaining their
    formulations, preprocessing restrictions and solution types. See the
    variant guide and legacy class docstrings for definitions and references.

    Examples::

        Problem(graph, terminals=[0, 3], max_degree=2)
        Problem(digraph, root=0, terminals=[3])
        Problem(graph, groups=[[0, 1], [3, 4]], node_costs={1: 2})
        Problem(variant="rectilinear", points=[(0, 0), (1, 1)])
    """

    variants = VARIANTS

    def __init__(
        self,
        graph=None,
        terminal_groups=None,
        *,
        terminals=None,
        variant=None,
        **options,
    ):
        """Build a configured problem, rejecting unknown or misplaced options.

        A graph is required except for ``rectilinear``, which takes ``points``.
        Solver options such as ``time_limit`` belong to :meth:`get_solution`.
        """
        spec = normalize_problem(
            graph, terminal_groups, terminals, variant, options, self.variants
        )
        self._spec, self.variant, self._implementation = build_problem(spec)

    def get_solution(self, *args, warm_start=None, **kwargs):
        """Solve with an optional feasible network for exact optimization.

        Pass original edge pairs, a NetworkX subgraph or a previous Solution.
        The network is validated and priced using this problem's data.
        """
        if warm_start is not None:
            kwargs["warm_start"] = warm_start
        if self._uses_classic_composition():
            return self._classic_composed_solution(*args, **kwargs)
        return self._implementation.get_solution(*args, **kwargs)

    def _classic_composed_solution(
        self, time_limit=300, log_file="", solver="highs", threads=None, exact=True,
        *, warm_start=None,
    ):
        import math

        from ._feature_composition import FeatureComposition

        # Composition's fourth positional argument is threads; the classic
        # signature uses that position for dual_ascent. Forward by name.
        solution = self._implementation.get_solution(
            time_limit=time_limit,
            log_file=log_file,
            solver=solver,
            threads=threads,
            exact=exact,
            **({"warm_start": warm_start} if warm_start is not None else {}),
        )
        nodes = {n for group in self._spec.terminal_groups for n in group}
        nodes.update(n for edge in solution.edges for n in edge)
        strategy = FeatureComposition(self._spec)
        result = strategy.decode(
            solution.edges, [n for n in self._spec.graph if n in nodes]
        )
        gap = solution.gap
        if math.isfinite(gap):
            # Mandatory-node costs shift both bounds equally; retain the
            # classic result's absolute bound difference in the full objective.
            gap *= max(1.0, abs(solution.objective)) / max(1.0, abs(result[2]))
        return strategy.solution(result, gap, solution.runtime)

    def _uses_classic_composition(self):
        from .objects import SteinerProblem

        return self.variant is None and isinstance(self._implementation, SteinerProblem)

    def get_optimal_solutions(self, *args, **kwargs):
        """Enumerate optima, retaining the selected variant's restrictions."""
        if (
            self._uses_classic_composition()
            or self.variant in {"group", "directed_group"}
            or (
                self._spec.budget is not None
                and self.variant in {"steiner", "directed", "hop_constrained"}
            )
        ):
            from ._feature_composition import FeatureComposition

            return FeatureComposition(self._spec).get_optimal_solutions(*args, **kwargs)
        return self._implementation.get_optimal_solutions(*args, **kwargs)

    def get_alternative_solutions(
        self,
        limit=10,
        relative_gap=0.05,
        min_edge_difference=1,
        time_limit=300,
        log_file="",
        solver="highs",
        threads=None,
    ):
        """Return minimal designs within relative_gap of a proven cost minimum.

        The baseline counts toward limit. Each pair differs on at least
        min_edge_difference original edges (symmetric difference). Each solve
        gets time_limit seconds. Results are greedy, not ordered by cost.
        """
        from ._feature_composition import FeatureComposition
        from ._feature_enumeration import alternatives

        spec = self._spec
        if (
            spec.requested_variant
            not in {
                None,
                "steiner",
                "directed",
                "group",
                "directed_group",
                "hop_constrained",
            }
            or spec.node_weights is not None
            or spec.node_prizes is not None
            or spec.penalty_cost is not None
            or spec.budget is not None
        ):
            raise TypeError("Alternative designs require a construction-cost Problem.")
        if spec.graph.is_multigraph() or any(u == v for u, v in spec.graph.edges):
            raise ValueError(
                "Alternative designs require a simple graph without loops."
            )
        return alternatives(
            FeatureComposition(spec),
            limit,
            relative_gap,
            min_edge_difference,
            time_limit,
            log_file,
            solver,
            threads,
        )

    @property
    def implementation(self):
        """The selected legacy object or private composition strategy.

        Inspect or modify model attributes here, for example
        ``problem.implementation.cut_stats``. Keeping access explicit avoids
        attribute assignments on a wrapper silently diverging from the solver.
        """
        return self._implementation
