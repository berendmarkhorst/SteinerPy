"""Shared original-space selections and flow constraints for feature combinations."""

import math
from time import perf_counter

import highspy as hp

from . import mathematical_model as mm
from ._feature_preprocessing import feasible_edges


class NoIncumbent(RuntimeError):
    def __init__(self, status):
        super().__init__(
            "Feature composition is infeasible or stopped without a feasible incumbent."
        )
        self.status = status


class SelectionModel:
    """Build the same linear constraints with either supported solver backend."""

    def __init__(self, spec, solver, time_limit, logfile, threads):
        self.spec = spec
        self.solver = solver.lower()
        self.env = None
        self._connectivity_roots = None
        self._oriented = False
        self._snapshot = None
        self.start = None
        if self.solver == "highs":
            self.model = mm.make_model(time_limit, logfile, threads)
        elif self.solver == "gurobi":
            mm._check_gurobipy()
            import gurobipy as gp

            self.env = gp.Env(empty=True)
            self.env.setParam("OutputFlag", 0)
            self.env.start()
            self.model = gp.Model(env=self.env)
            self.model.Params.TimeLimit = time_limit
            self.model.Params.Threads = mm._resolve_threads(threads)
            if logfile:
                self.model.Params.LogFile = logfile
        else:
            raise ValueError(
                "Unknown solver {!r}; choose 'highs' or 'gurobi'.".format(solver)
            )
        self.zero = self.variable(upper=0)
        self.nodes = {n: self.variable(binary=True) for n in spec.graph}
        edges = (
            feasible_edges(spec)
            if spec.options.get("preprocess", False)
            else spec.graph.edges
        )
        self.edges = {e: self.variable(binary=True) for e in edges}
        self.arcs = dict(self.edges)
        if not spec.graph.is_directed():
            self.arcs.update({(v, u): x for (u, v), x in self.edges.items()})
        self.incoming, self.outgoing = mm._arc_adjacency(self.arcs)
        for (u, v), edge in self.edges.items():
            self.add(edge <= self.nodes[u])
            self.add(edge <= self.nodes[v])
        incidence = mm._incident_edges(self.edges)
        if spec.max_degree is not None:
            for n in self.nodes:
                self.add(
                    self.sum(self.edges[e] for e in incidence.get(n, ()))
                    <= spec.max_degree
                )
        for n in spec.partial_terminals or ():
            self.add(self.sum(self.edges[e] for e in incidence.get(n, ())) <= 1)
        for n, (lower, upper) in spec.degree_limits.items():
            degree = self.sum(self.edges[e] for e in incidence.get(n, ()))
            if lower is not None:
                self.add(degree >= lower * self.nodes[n])
            if upper is not None:
                self.add(degree <= upper)
        for limits, variables, data in (
            (spec.edge_limits, self.edges, spec.graph.edges),
            (spec.node_limits, self.nodes, spec.graph.nodes),
        ):
            for key, (lower, upper) in limits.items():
                total = self.sum(data[i].get(key, 0) * x for i, x in variables.items())
                if lower is not None:
                    self.add(total >= lower)
                if upper is not None:
                    self.add(total <= upper)
        # Both orientations share the original edge before flow orientation.
        for edge in spec.mandatory_edges:
            self.add(self.arcs.get(edge, self.zero) == 1)
        for source, target in spec.dependencies:
            self.add(self._selection_var(*source) <= self._selection_var(*target))
        if spec.hop_limit is not None:
            self.add(self.sum(self.edges.values()) <= spec.hop_limit)
        self.edge_cost = self.sum(
            x * spec.graph.edges[e].get(spec.weight, 1) for e, x in self.edges.items()
        )
        node_cost = self.sum(
            x * (spec.node_costs or {}).get(n, 0) for n, x in self.nodes.items()
        )
        self.cost = self.edge_cost + node_cost
        if spec.node_budget is not None:
            self.add(node_cost <= spec.node_budget)
        if spec.budget is not None:
            self.add(self.edge_cost <= spec.budget)

    def _selection_var(self, kind, key):
        return self.nodes[key] if kind == "node" else self.arcs.get(key, self.zero)

    def variable(self, upper=1, binary=False):
        if self.solver == "highs":
            kind = hp.HighsVarType.kInteger if binary else hp.HighsVarType.kContinuous
            return self.model.addVariable(0, upper, type=kind)
        return self.model.addVar(lb=0, ub=upper, vtype="B" if binary else "C")

    def sum(self, values):
        # An anchored zero also handles edgeless graphs and constant objectives.
        return sum(values, 0 * self.zero)

    def add(self, constraint):
        self.model.addConstr(constraint)

    def flow(self, supplies, demands, capacity=1):
        """Require directed flow; undirected edge capacity is shared by its uses."""
        flows = {a: self.variable(upper=capacity) for a in self.arcs}
        for a, value in flows.items():
            self.add(value <= capacity * self.arcs[a])
        for n in self.nodes:
            balance = self.sum(flows[a] for a in self.outgoing.get(n, ()))
            balance -= self.sum(flows[a] for a in self.incoming.get(n, ()))
            self.add(balance == supplies.get(n, 0) - demands.get(n, 0))

    def attach_selected_nodes(self, roots):
        """Every selected node must be reachable from a required component root."""
        size = len(self.nodes)
        supplies = {r: self.variable(upper=size) for r in roots}
        for r, active in roots.items():
            self.add(supplies[r] <= size * active)
        self.flow(supplies, self.nodes, capacity=size)
        if not self._oriented:
            self._connectivity_roots = roots

    def orient_tree(self, root):
        # All demands can share a spanning tree directed away from a single root.
        self.arcs = self._parent_arcs({root: 1})
        self._oriented = True

    def strengthen_connectivity(self):
        # A reachable selection contains a forest rooted at the active roots.
        # Its parent arcs are witnesses, not restrictions on the selected edges.
        roots = self._connectivity_roots
        if roots is None:
            return
        self._connectivity_roots = None
        self._parent_arcs(roots)

    def _parent_arcs(self, roots):
        parents = {a: self.variable() for a in self.arcs}
        for (u, v), edge in self.edges.items():
            used = parents[u, v]
            if not self.spec.graph.is_directed():
                used = used + parents[v, u]
            self.add(used <= edge)
        for n, selected in self.nodes.items():
            self.add(
                self.sum(parents[a] for a in self.incoming.get(n, ()))
                == selected - roots.get(n, 0)
            )
        return parents

    def choices(self, groups, roots, optional):
        coverage = []
        for group in groups:
            connected = self.variable(binary=True)
            coverage.append(connected)
            if not optional:
                self.add(connected == 1)
            supplies = {r: self.variable() for r in roots}
            for r, active in roots.items():
                self.add(supplies[r] <= active)
            demands = {n: self.variable() for n in group}
            for n, demand in demands.items():
                self.add(demand <= self.nodes[n])
            self.add(self.sum(demands.values()) == connected)
            self.flow(supplies, demands)
        return coverage

    def _apply_start(self):
        from ._warm_start import apply_start

        edges, nodes = set(self.start[0]), set(self.start[1])
        if not edges <= self.edges.keys():
            raise ValueError("warm_start contains an edge excluded by preprocessing.")
        # Leave flow, orientation and group choices for the solver to complete.
        assignments = (
            (variable, int(key in selected))
            for variables, selected in ((self.edges, edges), (self.nodes, nodes))
            for key, variable in variables.items()
        )
        apply_start(self.model, self.solver, assignments)

    def solve(self, objective, deadline):
        self._snapshot = None
        # Extra rows help hard models but regress some easy ones. Only strengthen
        # an unfinished solve with enough time left to use the stronger model.
        probe = self._connectivity_roots is not None and deadline - perf_counter() > 2
        outcome = self._optimize(
            objective, min(deadline, perf_counter() + 1) if probe else deadline
        )
        if (
            not probe
            or outcome[0] != "incomplete"
            or not self._time_limit_reached()
            or perf_counter() >= deadline
        ):
            return outcome
        fallback = None
        if outcome[1]:
            values = (
                self.model.getSolution().col_value
                if self.solver == "highs"
                else self.model.getAttr("X", self.model.getVars())
            )
            fallback = (values, self.objective_value())
        self.strengthen_connectivity()
        outcome = self._optimize(objective, deadline)
        if fallback is not None and (
            not outcome[1] or self.objective_value() > fallback[1] + 1e-7
        ):
            self._snapshot = fallback
            return "incomplete", True
        return outcome

    def _time_limit_reached(self):
        # User interrupts and solver errors must not trigger another solve.
        if self.solver == "highs":
            return self.model.getModelStatus() == hp.HighsModelStatus.kTimeLimit
        from gurobipy import GRB

        return self.model.Status == GRB.TIME_LIMIT

    def _optimize(self, objective, deadline):
        remaining = max(0, deadline - perf_counter())
        if self.solver == "highs":
            self.model.setOptionValue("time_limit", remaining)
            mm._minimize_highs_mip(
                self.model,
                objective,
                self._apply_start if self.start is not None else None,
            )
            return mm._highs_outcome(self.model)
        from gurobipy import GRB

        self.model.Params.TimeLimit = remaining
        self.model.setObjective(objective, GRB.MINIMIZE)
        if self.start is not None:
            self._apply_start()
        self.model.optimize()
        return mm._gurobi_outcome(self.model, GRB)

    def value(self, variable):
        if self._snapshot is None:
            if self.solver == "gurobi":
                return variable.X
            self._snapshot = (
                self.model.getSolution().col_value,
                self.model.getObjectiveValue(),
            )
        return self._snapshot[0][variable.index]

    def selection(self):
        return (
            [e for e, x in self.edges.items() if self.value(x) > 0.5],
            [n for n, x in self.nodes.items() if self.value(x) > 0.5],
        )

    def objective_value(self):
        if self._snapshot is not None:
            return self._snapshot[1]
        return (
            self.model.getObjectiveValue()
            if self.solver == "highs"
            else self.model.ObjVal
        )

    def close(self):
        if self.env is not None:
            self.model.dispose()
            self.env.dispose()


def _checked_cost_matches(model, cost):
    native = model.objective_value()
    if math.isfinite(cost) and math.isfinite(native):
        if math.isclose(cost, native, rel_tol=1e-8, abs_tol=1e-7):
            return True
        # Keep a validated incumbent for tiny absolute roundoff, without a proof.
        # This allowance does not grow with cost or relax original feasibility.
        if abs(cost - native) <= 1e-6:
            return False
    raise RuntimeError(
        "Feature composition objective disagrees with original selections."
    )


def solve_selection(model, coverage, decode, time_limit, *, exact=True):
    """Share a deadline across coverage and cost phases, retaining valid incumbents."""

    def checked_selection(status, claimed):
        edges, nodes = model.selection()
        try:
            candidate = decode(edges, nodes)
            if candidate[3] < claimed:
                raise RuntimeError(
                    "Feature composition overstates connected requirements."
                )
            return candidate
        except RuntimeError:
            if status == "incomplete" and model.start is not None:
                return model.start
            raise

    started = perf_counter()
    deadline = started + time_limit
    start = model.start
    status, incumbent = model.solve(
        -model.sum(coverage) if coverage else model.cost, deadline
    )
    if not incumbent:
        if status == "incomplete" and start is not None:
            return start, math.inf, perf_counter() - started
        if status == "infeasible" and start is not None:
            raise RuntimeError(
                "Solver reported infeasibility despite a feasible warm_start."
            )
        raise NoIncumbent(status)
    claimed = round(sum(model.value(x) for x in coverage))
    result = checked_selection(status, claimed)
    gap = math.inf
    if not coverage:
        if status == "optimal" and _checked_cost_matches(model, result[2]):
            gap = 0
        if start is not None and start[2] < result[2]:
            if status == "optimal":
                _checked_cost_matches(model, start[2])
            result, gap = start, math.inf
    else:
        if start is not None and (-start[3], start[2]) < (-result[3], result[2]):
            result = start
        if start is not None and status == "optimal" and result[3] != claimed:
            raise RuntimeError("Proven coverage disagrees with a feasible selection.")
        if exact and status == "optimal" and perf_counter() < deadline:
            model.add(model.sum(coverage) == claimed)
            if start is not None:
                model.start = result
            cost_status, cost_incumbent = model.solve(model.cost, deadline)
            if start is not None and cost_status == "infeasible":
                raise RuntimeError("The proven coverage was declared infeasible.")
            if cost_incumbent:
                candidate = checked_selection(cost_status, claimed)
                cost_proven = cost_status == "optimal" and _checked_cost_matches(
                    model, candidate[2]
                )
                if candidate[2] <= result[2]:
                    result = candidate
                elif start is not None and cost_status == "optimal":
                    _checked_cost_matches(model, result[2])
                    cost_proven = False
                if cost_proven and result[3] == claimed:
                    gap = 0
    return result, gap, perf_counter() - started
