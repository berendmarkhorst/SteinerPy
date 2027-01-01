"""Enumerate minimal optima using original node/edge selections."""

import math
from time import perf_counter

from ._selection_model import NoIncumbent, SelectionModel, solve_selection
from .objects import AlternativeSolutionPool, OptimalSolutionPool


def _exclude_supersets(model, edges, nodes):
    model.add(
        model.sum(1 - model.edges[e] for e in edges)
        + model.sum(1 - model.nodes[n] for n in nodes)
        >= 1
    )


def enumerate_selections(strategy, limit, time_limit, logfile, solver, threads):
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
        raise ValueError("limit must be a non-negative integer.")
    if solver.lower() not in {"highs", "gurobi"}:
        raise ValueError("Unknown solver {!r}.".format(solver))
    solutions = []
    if limit == 0:
        return OptimalSolutionPool(solutions, exhausted=False)
    model = SelectionModel(strategy.spec, solver, time_limit, logfile, threads)
    try:
        coverage = strategy.configure(model)
        try:
            optimum, gap, _ = solve_selection(
                model,
                coverage if strategy.coverage_mode else [],
                strategy.decode,
                time_limit,
            )
        except NoIncumbent as error:
            return OptimalSolutionPool(
                solutions, exhausted=error.status == "infeasible"
            )
        if gap != 0:
            return OptimalSolutionPool(solutions, exhausted=False)
        model.add(model.cost == optimum[2])
        if strategy.coverage_mode:
            model.add(model.sum(coverage) == optimum[3])
        size = model.sum(model.nodes.values()) + model.sum(model.edges.values())
        while len(solutions) < limit:
            started = perf_counter()
            status, incumbent = model.solve(size, started + time_limit)
            if status == "infeasible":
                return OptimalSolutionPool(solutions, exhausted=True)
            if status != "optimal" or not incumbent:
                return OptimalSolutionPool(solutions, exhausted=False)
            result = strategy.decode(*model.selection())
            if not math.isclose(result[2], optimum[2], rel_tol=1e-8, abs_tol=1e-7) or (
                strategy.coverage_mode and result[3] != optimum[3]
            ):
                raise RuntimeError(
                    "Enumeration returned a selection outside the proven optimum."
                )
            solutions.append(strategy.solution(result, 0, perf_counter() - started))
            edges, nodes = result[:2]
            # Minimum cardinality proves minimality; exclude this selection and its supersets.
            _exclude_supersets(model, edges, nodes)
        return OptimalSolutionPool(solutions, exhausted=False)
    finally:
        model.close()


def alternatives(
    strategy, limit, tolerance, distance, time_limit, logfile, solver, threads
):
    if (
        isinstance(tolerance, bool)
        or not isinstance(tolerance, (float, int))
        or not math.isfinite(tolerance)
        or tolerance < 0
    ):
        raise ValueError("relative_gap must be finite and non-negative.")
    if isinstance(distance, bool) or not isinstance(distance, int) or distance < 1:
        raise ValueError("min_edge_difference must be a positive integer.")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
        raise ValueError("limit must be a non-negative integer.")
    baseline = enumerate_selections(
        strategy, min(limit, 1), time_limit, logfile, solver, threads
    )
    if not baseline:
        return AlternativeSolutionPool([], None, baseline.exhausted)
    first = baseline.solutions[0]
    best = first.objective
    first.relative_deviation = 0.0
    pool = AlternativeSolutionPool([first], best, False)
    if limit == 1:
        return pool
    if distance > strategy.spec.graph.number_of_edges():
        pool.exhausted = True
        return pool
    ceiling = best * (1 + tolerance)
    if not math.isfinite(ceiling):
        raise ValueError("relative_gap gives a non-finite cost limit.")
    accepted = [set(first.edges)]
    model = SelectionModel(strategy.spec, solver, time_limit, logfile, threads)
    try:
        strategy.configure(model)
        model.add(model.cost <= ceiling)
        size = model.sum(model.nodes.values()) + model.sum(model.edges.values())
        edges, nodes = first.edges, first.selected_nodes
        while len(pool) < limit:
            # Exclude every minimal selection and its supersets, even if too similar.
            _exclude_supersets(model, edges, nodes)
            started = perf_counter()
            status, incumbent = model.solve(size, started + time_limit)
            if status == "infeasible":
                pool.exhausted = True
                break
            if status != "optimal" or not incumbent:
                break
            result = strategy.decode(*model.selection())
            edges, nodes, cost = result[:3]
            if cost > ceiling and not math.isclose(cost, ceiling, rel_tol=1e-12):
                if cost <= ceiling + 1e-7:
                    continue
                raise RuntimeError("Alternative exceeds the cost limit.")
            if cost < best - 1e-7:
                raise RuntimeError("Alternative outside the proven cost interval.")
            # A diversity constraint inside the model could reward redundant edges.
            candidate = set(edges)
            if any(len(candidate ^ prior) < distance for prior in accepted):
                continue
            deviation = max(0, cost - best)
            solution = strategy.solution(
                result, deviation / max(1, abs(cost)), perf_counter() - started
            )
            solution.relative_deviation = deviation / best if best else 0.0
            pool.solutions.append(solution)
            accepted.append(candidate)
        return pool
    finally:
        model.close()
