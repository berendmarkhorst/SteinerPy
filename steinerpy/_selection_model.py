"""Shared original-space selections and flow constraints for feature combinations."""

import math
from time import perf_counter

import highspy as hp
import networkx as nx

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
        self._fallback = None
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
        self._connectivity_roots = roots
        self._attachment_roots = roots

    def strengthen_connectivity(self):
        # A reachable selection contains a forest rooted at the active roots.
        # Its parent arcs are witnesses, not restrictions on the selected edges.
        roots = self._connectivity_roots
        if roots is None:
            return
        self._connectivity_roots = None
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

    def separate_connectivity(self, objective, deadline, max_rounds=3):
        """Add selected-node cuts from bounded root-LP separation.

        A selected node must be reachable from an active root. Root arcs from
        a super-source allow separate forest components and optional roots.
        Original flows remain responsible for each terminal/group requirement.
        """
        roots = getattr(self, "_attachment_roots", None)
        if not roots:
            return 0
        source = object()
        variables = dict(self.arcs)
        variables.update({(source, r): active for r, active in roots.items()})
        graph = nx.DiGraph()
        graph.add_nodes_from([source, *self.nodes])
        added, seen = 0, set()
        for _ in range(max_rounds):
            if perf_counter() >= deadline:
                break
            values = self._relaxation_values(objective, deadline)
            if values is None:
                break

            def value(variable):
                return (float(variable) if isinstance(variable, (int, float))
                        else values[variable.index])

            capacities = {a: max(0.0, value(x)) for a, x in variables.items()}
            graph.add_edges_from((u, v, {"capacity": c})
                                 for (u, v), c in capacities.items())
            count = 0
            for node, selected in self.nodes.items():
                if perf_counter() >= deadline or added >= 128:
                    return added
                demand = value(selected)
                if demand <= 1e-7:
                    continue
                capacity, (_, sink_side) = nx.minimum_cut(graph, source, node)
                if capacity >= demand - 1e-7:
                    continue
                # Include zero-valued edges/roots: they may enter later solutions.
                crossing = tuple(a for a in variables
                                 if a[0] not in sink_side and a[1] in sink_side)
                key = (node, crossing)
                if key in seen:
                    continue
                if sum(value(variables[a]) for a in crossing) >= demand - 1e-7:
                    continue
                self.add(self.sum(variables[a] for a in crossing) >= selected)
                seen.add(key)
                count += 1
                added += 1
            if not count:
                break
        return added

    def _relaxation_values(self, objective, deadline):
        remaining = max(0, deadline - perf_counter())
        if self.solver == "highs":
            previous = self.model.getOptionValue("solve_relaxation")[1]
            self.model.setOptionValue("solve_relaxation", True)
            try:
                self.model.setOptionValue("time_limit", remaining)
                self.model.minimize(objective)
                if self.model.getModelStatus() == hp.HighsModelStatus.kOptimal:
                    return self.model.getSolution().col_value
                return None
            finally:
                self.model.setOptionValue("solve_relaxation", previous)
        from gurobipy import GRB

        self.model.setObjective(objective, GRB.MINIMIZE)
        self.model.update()
        relaxed = self.model.relax()
        try:
            relaxed.Params.TimeLimit = remaining
            relaxed.optimize()
            if relaxed.Status == GRB.OPTIMAL:
                return relaxed.getAttr("X", relaxed.getVars())
            return None
        finally:
            relaxed.dispose()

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

    def solve(self, objective, deadline):
        self._fallback = None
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
        self.separate_connectivity(
            objective, min(deadline, perf_counter() + min(1,
                           max(0, deadline - perf_counter()) / 4))
        )
        outcome = self._optimize(objective, deadline)
        if fallback is not None and (
            not outcome[1] or self.objective_value() > fallback[1] + 1e-7
        ):
            self._fallback = fallback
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
            self.model.minimize(objective)
            return mm._highs_outcome(self.model)
        from gurobipy import GRB

        self.model.Params.TimeLimit = remaining
        self.model.setObjective(objective, GRB.MINIMIZE)
        self.model.optimize()
        return mm._gurobi_outcome(self.model, GRB)

    def value(self, variable):
        if self._fallback is not None:
            return self._fallback[0][variable.index]
        return (
            self.model.variableValue(variable) if self.solver == "highs" else variable.X
        )

    def selection(self):
        return (
            [e for e, x in self.edges.items() if self.value(x) > 0.5],
            [n for n, x in self.nodes.items() if self.value(x) > 0.5],
        )

    def objective_value(self):
        if self._fallback is not None:
            return self._fallback[1]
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


def solve_selection(model, coverage, decode, time_limit):
    """Share a deadline across coverage and cost phases, retaining valid incumbents."""
    started = perf_counter()
    deadline = started + time_limit
    status, incumbent = model.solve(
        -model.sum(coverage) if coverage else model.cost, deadline
    )
    if not incumbent:
        raise NoIncumbent(status)
    result = decode(*model.selection())
    gap = math.inf
    if not coverage and status == "optimal" and _checked_cost_matches(model, result[2]):
        gap = 0
    if coverage:
        claimed = round(sum(model.value(x) for x in coverage))
        if result[3] < claimed:
            raise RuntimeError("Feature composition overstates connected requirements.")
        gap = math.inf
        if status == "optimal" and perf_counter() < deadline:
            model.add(model.sum(coverage) == claimed)
            cost_status, cost_incumbent = model.solve(model.cost, deadline)
            if cost_incumbent:
                candidate = decode(*model.selection())
                cost_proven = cost_status == "optimal" and _checked_cost_matches(
                    model, candidate[2]
                )
                if candidate[3] < claimed:
                    raise RuntimeError(
                        "Feature composition overstates connected requirements."
                    )
                if candidate[2] <= result[2]:
                    result = candidate
                if cost_proven and result[3] == claimed:
                    gap = 0
    return result, gap, perf_counter() - started
