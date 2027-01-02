import highspy as hp
import logging
import networkx as nx
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from time import perf_counter
from typing import TYPE_CHECKING, Dict, List, Optional, Set, Tuple, Union

from ._objective import ObjectiveSpec
from ._fastgraph import (
    HAS_SCIPY, FLOW_SCALE, get_arc_csr, min_cut_scipy,
    capacity_support, reachable_mask,
)

if TYPE_CHECKING:
    from .objects import BaseSteinerProblem, PrizeCollectingProblem, SteinerProblem

try:
    from _steinerpy_native import cuts as _native_cuts
except ImportError:
    _native_cuts = None

# Configure logging
logging.basicConfig(level=logging.INFO)


def _resolve_threads(threads) -> int:
    """Resolve a HiGHS/Gurobi thread count.

    ``None`` -> read ``STEINERPY_THREADS`` env var, else 0 (solver default: all
    cores).  ``0`` keeps the solver default.  A positive int is used verbatim.
    """
    if threads is None:
        env = os.environ.get("STEINERPY_THREADS")
        if env is not None:
            try:
                return max(0, int(env))
            except ValueError:
                return 0
        return 0
    try:
        return max(0, int(threads))
    except (TypeError, ValueError):
        return 0


def _highs_outcome(model: hp.HighsModel) -> Tuple[str, bool]:
    """Classify a HiGHS termination without reading an invalid solution.

    The boolean reports whether a primal incumbent is available. In particular,
    a time-limit status is *incomplete* even when HiGHS happened to close the
    numerical MIP gap; only ``kOptimal`` is treated as an optimality proof.
    """
    status = model.getModelStatus()
    if status == hp.HighsModelStatus.kInfeasible:
        return "infeasible", False
    if status in (
        hp.HighsModelStatus.kUnbounded,
        hp.HighsModelStatus.kUnboundedOrInfeasible,
        hp.HighsModelStatus.kNotset,
        hp.HighsModelStatus.kLoadError,
        hp.HighsModelStatus.kModelError,
        hp.HighsModelStatus.kPresolveError,
        hp.HighsModelStatus.kSolveError,
        hp.HighsModelStatus.kPostsolveError,
        hp.HighsModelStatus.kUnknown,
    ):
        return "incomplete", False
    try:
        has_incumbent = bool(model.getSolution().value_valid)
    except Exception:  # pragma: no cover - defensive for old highspy releases
        has_incumbent = False
    if not has_incumbent:
        return "incomplete", False
    if status == hp.HighsModelStatus.kOptimal:
        return "optimal", True
    return "incomplete", True


def _solution_value(model, solver="highs"):
    """Read a validated incumbent once per extraction, before any re-solve."""
    if solver == "gurobi":
        return lambda var: var.X
    # highspy's variableValue copies all columns even for a single variable.
    columns = model.getSolution().col_value
    return lambda var: columns[var.index]


def _gurobi_outcome(model, GRB) -> Tuple[str, bool]:
    """Gurobi counterpart of :func:`_highs_outcome`."""
    if model.SolCount <= 0:
        if model.Status == GRB.INFEASIBLE:
            return "infeasible", False
        return "incomplete", False
    if model.Status == GRB.OPTIMAL:
        return "optimal", True
    return "incomplete", True


def _stop_after_first_incumbent(model, solver):
    """Stop MIP search early; cut separation still validates connectivity."""
    if solver == "highs":
        status = model.setOptionValue("mip_max_improving_sols", 1)
        if status != hp.HighsStatus.kOk:
            raise RuntimeError("HiGHS could not enable first-incumbent solving.")
    else:
        model.Params.SolutionLimit = 1


# Only the native batch solver inherits an explicit solver thread budget.
# Python-side sparse allocation can outweigh parallelism on the SciPy path.
def _sep_thread_count(solver_threads=1) -> int:
    env = os.environ.get("STEINERPY_SEP_THREADS")
    if env is not None:
        try:
            return max(1, int(env))
        except ValueError:
            pass
    return max(1, min(8, solver_threads)) if _native_cuts is not None else 1


# Below this many independent min-cut tasks per group it is not worth paying the
# thread-pool dispatch overhead; run them serially instead.
_SEP_PARALLEL_MIN_TASKS = 4


def _nested_cut_rounds() -> int:
    """Extra *nested cuts* per violated terminal (Koch & Martin 1998, Sect. 4).

    After a violated minimum cut is found, its arcs' capacities are raised to 1
    (as if fully selected) and the max-flow is re-run; while the new minimum cut
    is still violated it is added as well.  Each round yields a structurally
    different cut for the price of one extra max-flow, which typically collapses
    the number of LP/MIP re-solve rounds in the cut loop.  Configure with
    ``STEINERPY_NESTED_CUTS`` (0 disables); only extra max-flows are spent on
    terminals whose first cut was violated.

    The default is 1: on the HiGHS path every added row is carried through a
    full MIP re-solve each round, and benchmarking showed one nested cut per
    violated terminal is a consistent win (~1.25x on tree and forest) while
    three bloat the model enough to cost more than the rounds they save.
    """
    env = os.environ.get("STEINERPY_NESTED_CUTS")
    if env is not None:
        try:
            return max(0, int(env))
        except ValueError:
            pass
    return 1


def _lp_cut_rounds() -> int:
    """Maximum rounds of cut separation on the LP *relaxation* (HiGHS path).

    Before the integer cut loop starts, connectivity cuts are separated on the
    LP relaxation: each round is a cheap LP re-solve instead of a full
    branch-and-bound run, and the cuts found strengthen the root bound of every
    subsequent MIP solve — the standard root-separation scheme of
    branch-and-cut Steiner codes (Koch & Martin 1998).  Configure with
    ``STEINERPY_LP_CUT_ROUNDS`` (0 disables the LP phase).
    """
    env = os.environ.get("STEINERPY_LP_CUT_ROUNDS")
    if env is not None:
        try:
            return max(0, int(env))
        except ValueError:
            pass
    return 50


def _cut_purge_age() -> int:
    """Consecutive inactive solves before a generated cut is deleted.

    ``0`` (the default) disables purging. A positive value enables the
    experimental cut-pool policy described by Schmidt, Zey & Margot (2021,
    Sec. 5.1.1): generated rows whose slack stays positive for that many
    consecutive re-solves are removed and may be generated again later.
    """
    env = os.environ.get("STEINERPY_CUT_PURGE_AGE")
    if env is not None:
        try:
            return max(0, int(env))
        except ValueError:
            pass
    return 0


@dataclass
class _CutRecord:
    """Mutable bookkeeping for one active generated HiGHS row."""

    row_id: int
    lower_bound: float
    age: int = 0
    last_slack: float = 0.0
    last_active_iteration: int = 0


class _HighsCutPool:
    """Age and optionally purge dynamically generated HiGHS cuts.

    Only rows added through :meth:`add` are managed; structural constraints
    and dual-ascent seed cuts are deliberately permanent. Signatures prevent
    active duplicates. A purged signature remains eligible for later
    separation, which preserves exactness when a formerly inactive cut becomes
    violated again.
    """

    def __init__(self, model: hp.HighsModel, purge_age: Optional[int] = None,
                 tolerance: float = 1e-7):
        self.model = model
        self.purge_age = _cut_purge_age() if purge_age is None else max(
            0, int(purge_age)
        )
        self.tolerance = tolerance
        self._records: Dict[object, _CutRecord] = {}
        self._purged_signatures: Set[object] = set()
        self.cuts_added = 0
        self.cuts_purged = 0
        self.cuts_reintroduced = 0
        self.solve_rounds = 0
        self.separation_rounds = 0
        self.lp_resolve_time = 0.0
        self.mip_resolve_time = 0.0
        self.peak_active_cuts = 0
        self.peak_model_rows = model.getNumRow()
        self._sync_stats()

    def _sync_stats(self):
        stats = {
            "purge_age": self.purge_age,
            "solve_rounds": self.solve_rounds,
            "separation_rounds": self.separation_rounds,
            "cuts_added": self.cuts_added,
            "active_cuts": len(self._records),
            "active_model_rows": self.model.getNumRow(),
            "peak_active_cuts": self.peak_active_cuts,
            "peak_model_rows": self.peak_model_rows,
            "cuts_purged": self.cuts_purged,
            "cuts_reintroduced": self.cuts_reintroduced,
            "lp_resolve_time": self.lp_resolve_time,
            "mip_resolve_time": self.mip_resolve_time,
        }
        self.model.steinerpy_cut_stats = stats
        return stats

    @property
    def stats(self):
        """Snapshot of counters suitable for benchmark output."""
        return dict(self._sync_stats())

    def add(self, signature, expression, lower_bound: float) -> bool:
        """Add a cut unless its canonical signature is already active."""
        if signature in self._records:
            return False
        constraint = self.model.addConstr(expression >= lower_bound)
        self._records[signature] = _CutRecord(
            row_id=constraint.index, lower_bound=float(lower_bound)
        )
        self.cuts_added += 1
        if signature in self._purged_signatures:
            self.cuts_reintroduced += 1
        self.peak_active_cuts = max(self.peak_active_cuts, len(self._records))
        self.peak_model_rows = max(
            self.peak_model_rows, self.model.getNumRow()
        )
        self._sync_stats()
        return True

    def record_solve(self, phase: str, elapsed: float):
        """Record one LP or MIP re-solve for benchmark diagnostics."""
        self.solve_rounds += 1
        if phase == "lp":
            self.lp_resolve_time += elapsed
        else:
            self.mip_resolve_time += elapsed
        self._sync_stats()

    def record_separation(self):
        """Record one minimum-cut separation pass."""
        self.separation_rounds += 1
        self._sync_stats()

    def age_and_purge(self) -> int:
        """Update inactivity ages from the last solve and delete stale rows.

        Callers invoke this only when another re-solve is already required:
        deleting rows invalidates HiGHS' cached primal solution.
        """
        if self.purge_age <= 0 or not self._records:
            self._sync_stats()
            return 0

        solution = self.model.getSolution()
        if not solution.value_valid:
            self._sync_stats()
            return 0

        row_values = solution.row_value
        stale = []
        for signature, record in self._records.items():
            slack = row_values[record.row_id] - record.lower_bound
            record.last_slack = slack
            if slack <= self.tolerance:
                record.age = 0
                record.last_active_iteration = self.solve_rounds
            else:
                record.age += 1
                if record.age >= self.purge_age:
                    stale.append((record.row_id, signature))

        if not stale:
            self._sync_stats()
            return 0

        import numpy as np

        deleted_rows = sorted(row_id for row_id, _signature in stale)
        self.model.deleteRows(
            len(deleted_rows), np.asarray(deleted_rows, dtype=np.int32)
        )
        for _row_id, signature in stale:
            del self._records[signature]
            self._purged_signatures.add(signature)

        # HiGHS compacts row indices after batch deletion. Keep every surviving
        # record aligned with its physical row for the next slack inspection.
        for record in self._records.values():
            record.row_id -= sum(
                deleted < record.row_id for deleted in deleted_rows
            )

        self.cuts_purged += len(stale)
        self._sync_stats()
        return len(stale)


def make_model(time_limit: float, logfile: str = "", threads=None) -> hp.HighsModel:
    """
    Creates a HiGHS model with the given time limit and logfile.

    :param time_limit: time limit in seconds for the HiGHS model.
    :param logfile: path to logfile.
    :param threads: HiGHS thread count.  ``None`` -> ``STEINERPY_THREADS`` env or
        the solver default (all cores); ``0`` -> solver default; positive int ->
        that many threads.  Multithreading parallelises the MIP branch-and-bound.
    :return: HiGHS model.
    """
    # Create model
    model = hp.Highs()
    model.setOptionValue("time_limit", time_limit)
    model.setOptionValue("output_flag", False)  # Disable/enable console output

    nthreads = _resolve_threads(threads)
    model._steinerpy_threads = nthreads
    try:
        model.setOptionValue("threads", nthreads)
        # Enable parallel MIP/simplex unless the caller pinned a single thread.
        if nthreads != 1:
            model.setOptionValue("parallel", "on")
    except Exception:  # pragma: no cover - older highspy without the option
        pass

    # Clear the logfile and start logging
    if logfile != "":
        with open(logfile, "w") as _:
            pass
        model.setOptionValue("log_file", logfile)

    return model


def _minimize_highs_mip(model, objective, reapply_start=None):
    if reapply_start is None:
        return model.minimize(objective)
    # Changing objective coefficients clears a pending HiGHS solution.
    model.setObjective(objective, hp.ObjSense.kMinimize)
    reapply_start()
    return model.run()


def _minimize_highs_lp(model, objective):
    # Forced parallel simplex can stall tiny cut relaxations (issue #85).
    # Let HiGHS choose for this LP; retain the caller's MIP parallelism.
    # shortcut: older HiGHS needs this workaround; remove when its minimum is 1.15.
    if (hp.HIGHS_VERSION_MAJOR, hp.HIGHS_VERSION_MINOR) >= (1, 15):
        return model.minimize(objective)
    parallel = model.getOptionValue("parallel")[1]
    if parallel != "on":
        return model.minimize(objective)
    try:
        model.setOptionValue("parallel", "choose")
        return model.minimize(objective)
    finally:
        model.setOptionValue("parallel", parallel)


def _arc_adjacency(arcs) -> Tuple[Dict, Dict]:
    """Per-node incoming/outgoing arc lists, built in one pass over ``arcs``.

    The model builders need "arcs entering v" / "arcs leaving v" for many nodes
    (and, for the forest model, for every terminal group); scanning the full arc
    list per node makes model construction O(|V|·|A|).  Building the adjacency
    once keeps it O(|A|).

    :return: ``(in_arcs, out_arcs)`` dicts mapping node -> list of arcs.
    """
    in_arcs: Dict = {}
    out_arcs: Dict = {}
    for a in arcs:
        out_arcs.setdefault(a[0], []).append(a)
        in_arcs.setdefault(a[1], []).append(a)
    return in_arcs, out_arcs


def _incident_edges(edges) -> Dict:
    """Per-node incident edge lists, built in one pass over ``edges``."""
    incident: Dict = {}
    for e in edges:
        incident.setdefault(e[0], []).append(e)
        incident.setdefault(e[1], []).append(e)
    return incident


def _degree_incidence(steiner_problem):
    if hasattr(steiner_problem, '_degree_arc_groups'):
        return steiner_problem._degree_arc_groups
    return _incident_edges(getattr(steiner_problem, '_degree_edges', steiner_problem.edges))


def _selection_graph(steiner_problem, selected_edges):
    graph_type = (
        nx.DiGraph
        if isinstance(steiner_problem.graph, nx.DiGraph)
        else nx.Graph
    )
    selected = graph_type()
    selected.add_nodes_from(steiner_problem.nodes)
    selected.add_edges_from(selected_edges)
    return selected


def _groups_reachable(steiner_problem, selected_edges, skipped=None) -> bool:
    """Validate required terminal reachability in an extracted incumbent."""
    skipped = skipped or set()
    selected = _selection_graph(steiner_problem, selected_edges)
    for group_id, group in enumerate(steiner_problem.terminal_groups):
        root = steiner_problem.roots[group_id]
        required = {t for t in group if t != root and (group_id, t) not in skipped}
        if required and not required.issubset(nx.descendants(selected, root)):
            return False
    return True


def get_terminals(terminal_group: List[List]) -> List:
    """
    Turns a nested list of terminals into a list of terminals.

    :param terminal_group: nested list of terminals.
    :return: list of terminals.
    """
    return [t for group in terminal_group for t in group]

def terminal_groups_without_root(terminal_group: List[List], roots: List, group_index: int) -> List:
    """
    Get terminal groups until index k without kth root.

    Order-preserving (first-occurrence) and deduplicated -- callers iterate
    this directly to add model constraints, and a plain ``set`` would make
    that iteration order (and therefore, when multiple optima exist, which
    tied solution HiGHS/Gurobi returns) depend on Python's per-process
    ``PYTHONHASHSEED``-randomized string hashing rather than on the problem
    itself.

    :param terminal_group: nested list of terminals.
    :param roots: list of roots.
    :param group_index: index of the terminal group.
    :return: subset of terminal groups from index k to K.
    """
    if len(terminal_group[0]) > 0:
        root = roots[group_index]
        return [t for t in dict.fromkeys(get_terminals(terminal_group[group_index:])) if t != root]
    else:
        return []

def get_terminal_groups_until_k(terminal_groups: List[List], group_index: int) -> List:
    """
    Get terminal groups until index k.

    Order-preserving (first-occurrence) and deduplicated -- see
    :func:`terminal_groups_without_root` for why plain ``set`` iteration
    order here would leak ``PYTHONHASHSEED``-dependent non-determinism into
    the model.

    :param terminal_groups: nested list of terminals.
    :param group_index: index of the terminal group.
    :return: subset of terminal groups up till index k.
    """
    return list(dict.fromkeys(get_terminals(terminal_groups[:group_index])))

def add_directed_constraints(model: hp.HighsModel, steiner_problem: 'SteinerProblem') -> Tuple[hp.HighsModel, Dict[str, hp.HighsVarType]]:
    """
    Adds DO-D constraints to the model (see Markhorst et al. 2025)

    :param model: HiGHS model.
    :param steiner_problem: AutomatedPipeRouting-object.
    :return: HiGHS model with DO-D constraints and decision variables.
    """
    # Sets
    group_indices = range(len(steiner_problem.terminal_groups))
    k_indices = [(k, l) for k in group_indices for l in group_indices if l >= k]
    in_arcs, out_arcs = _arc_adjacency(steiner_problem.arcs)

    # Decision variables
    x = {e: model.addVariable(0, 1, name=f"x[{e}]") for e in steiner_problem.edges}
    y1 = {a: model.addVariable(0, 1, name=f"y1[{a}]") for a in steiner_problem.arcs}
    y2 = {(group_id, a): model.addVariable(0, 1, name=f"y2[{group_id},{a}]") for group_id in group_indices
          for a in steiner_problem.arcs}
    z = {(k, l): model.addVariable(0, 1, name=f"z[{k},{l}]") for k, l in k_indices}

    model.setInteger(range(model.getNumCol()))

    # Constraint 1: connection between y2 and y1
    for group_id in group_indices:
        for a in steiner_problem.arcs:
            model.addConstr(y2[group_id, a] <= y1[a])

    # Constraint 2: indegree of each vertex cannot exceed 1
    for v in steiner_problem.nodes:
        incoming = [y1[a] for a in in_arcs.get(v, ())]
        if incoming:
            model.addConstr(sum(incoming) <= 1)

    # Constraint 3: connection between y1 and x
    # (v, u) in y1 but not in x means the reverse direction is only a
    # synthesized arc for an undirected edge (objects.py mirrors every edge
    # into arcs, but x is keyed on edges only) -- both directions share the
    # one edge-cost variable x[(u, v)]. If (v, u) is *also* in x, it is a
    # genuine independent edge/arc (e.g. a real 2-cycle in a DiGraph) with its
    # own cost, so it must not be bundled with (u, v): otherwise selecting one
    # direction forces x on the other, unused direction too, inflating the
    # objective (see https://github.com/berendmarkhorst/SteinerPy/issues/30).
    # Equality (not merely <=) ties x to actual usage: with only "<=" a
    # zero-cost edge is free to flip x to 1 without being used by y1 at all,
    # since doing so leaves the objective unchanged -- get_optimal_solutions'
    # no-good cuts key off x, so such a phantom edge was counted as a distinct
    # "solution" even though it isn't part of the arborescence.
    for u, v in steiner_problem.edges:
        if (v, u) in y1 and (v, u) not in x:
            model.addConstr(y1[(u, v)] + y1[(v, u)] == x[(u, v)])
        else:
            model.addConstr(y1[(u, v)] == x[(u, v)])

    # Constraint 4: enforce terminal group rooted at one root
    for group_id_k in group_indices:
        model.addConstr(sum(z[group_id_l, group_id_k] for group_id_l in group_indices
                            if group_id_l <= group_id_k) == 1)

    # Constraint 5: enforce one root per arborescence
    for group_id_k in group_indices:
        for group_id_l in group_indices:
            if group_id_l > group_id_k:
                model.addConstr(z[group_id_k, group_id_k] >= z[group_id_k, group_id_l])

    # Constraint 6: terminals in T^{1···k−1} cannot attach to root r k
    for group_id_k in group_indices:
        for t in get_terminal_groups_until_k(steiner_problem.terminal_groups, group_id_k):
            incoming = [y2[group_id_k, a] for a in in_arcs.get(t, ())]
            if incoming:
                model.addConstr(sum(incoming) == 0)

    # Constraint 7: indegree at most outdegree for Steiner points
    # Iterate steiner_problem.nodes' own order, not steiner_points' raw `set`
    # order directly -- see Constraint 8 below for why that matters.
    for v in steiner_problem.nodes:
        if v not in steiner_problem.steiner_points:
            continue
        entering = [y1[a] for a in in_arcs.get(v, ())]
        leaving = [y1[a] for a in out_arcs.get(v, ())]
        if entering:
            out_degree_sum = sum(leaving) if leaving else 0
            model.addConstr(sum(entering) <= out_degree_sum)

    # Constraint 8: indegree at most outdegree per terminal group
    for group_id_k in group_indices:
        # Iterate steiner_problem.nodes in its own order, not the arbitrary
        # (PYTHONHASHSEED-dependent) order a `set` difference would yield --
        # see terminal_groups_without_root's own docstring for why that
        # matters for constraint-order determinism.
        excluded = set(terminal_groups_without_root(steiner_problem.terminal_groups, steiner_problem.roots, group_id_k))
        for v in steiner_problem.nodes:
            if v in excluded:
                continue
            entering = [y2[group_id_k, a] for a in in_arcs.get(v, ())]
            leaving = [y2[group_id_k, a] for a in out_arcs.get(v, ())]
            if entering:
                out_degree_sum = sum(leaving) if leaving else 0
                model.addConstr(sum(entering) <= out_degree_sum)

    # Constraint 9: connect y2 and z
    for group_id_k in group_indices:
        for group_id_l in group_indices:
            if group_id_l > group_id_k:
                incoming = [y2[group_id_k, a] for a in in_arcs.get(steiner_problem.roots[group_id_l], ())]
                if incoming:
                    model.addConstr(sum(incoming) <= z[group_id_k, group_id_l])

    return model, x, y1, y2, z


def demand_and_supply_directed(steiner_problem: 'SteinerProblem', group_id_k: int, t: Tuple, v: Tuple, z: hp.HighsVarType, t_group: int = None) -> Union[hp.HighsVarType, int]:
    """
    Calculate the demand and supply for a directed model.

    :param cc_k: The current connected component.
    :param t: A terminal represented as a tuple of integers.
    :param v: A vertex represented as a tuple of integers.
    :param z: The decision variable z.
    :param t_group: index of the terminal group containing ``t``; looked up when
        omitted (callers in a loop should precompute it once per terminal).
    :return: The value of z if the vertex is the root, -z if the vertex is a terminal, and 0 otherwise.
    """

    # We assume terminals are disjoint from each other
    if t_group is None:
        t_group = [group_id for group_id, group in enumerate(steiner_problem.terminal_groups) if t in group][0]

    if v == steiner_problem.roots[group_id_k]:
        return z[(group_id_k, t_group)]
    elif v == t:
        return -z[(group_id_k, t_group)]
    else:
        return 0


def add_flow_constraints(model, steiner_problem: 'SteinerProblem', z: Dict, y2: Dict,
                         *, add_variable=None) -> Tuple:
    """Route each terminal's flow from the root assigned by z."""
    if add_variable is None:
        add_variable = model.addVariable
    # Decision variables: continuous flow in [0, 1].  Integrality of f is not
    # needed: for any fixed integer values of y2 and z each (group, t) block is
    # a unit s-t flow problem with integral capacities, and f never enters the
    # objective — so relaxing f keeps the model exact while removing
    # O(|T|·|A|) integer columns from branch-and-bound.
    group_indices = range(len(steiner_problem.terminal_groups))
    f = {(group_id, t, a): add_variable(0, 1, name=f"f[{group_id},{a}]") for group_id in group_indices
          for t in terminal_groups_without_root(steiner_problem.terminal_groups, steiner_problem.roots, group_id) for a in steiner_problem.arcs}

    in_arcs, out_arcs = _arc_adjacency(steiner_problem.arcs)
    t_to_group = {t: gid for gid, group in enumerate(steiner_problem.terminal_groups)
                  for t in group}

    # Constraint 1: flow conservation
    for v in steiner_problem.nodes:
        arcs_out = out_arcs.get(v, ())
        arcs_in = in_arcs.get(v, ())
        for group_id in group_indices:
            for t in terminal_groups_without_root(steiner_problem.terminal_groups, steiner_problem.roots, group_id):
                demand_and_supply = demand_and_supply_directed(
                    steiner_problem, group_id, t, v, z, t_group=t_to_group[t])
                if not arcs_out and not arcs_in and isinstance(demand_and_supply, (int, float)):
                    continue  # An isolated root or terminal still needs its flow constraint.
                first_term = sum(f[group_id, t, a] for a in arcs_out) if arcs_out else 0
                second_term = sum(f[group_id, t, a] for a in arcs_in) if arcs_in else 0
                left_hand_side = first_term - second_term
                model.addConstr(left_hand_side == demand_and_supply)

    # Constraint 2: connection between f and y2
    for group_id in group_indices:
        for t in terminal_groups_without_root(steiner_problem.terminal_groups, steiner_problem.roots, group_id):
            for a in steiner_problem.arcs:
                left_hand_side = f[group_id, t, a]
                right_hand_side = y2[group_id, a]
                model.addConstr(left_hand_side <= right_hand_side)

    # Constraint 3: prevent flow from leaving a terminal
    for group_id in group_indices:
        for t in terminal_groups_without_root(steiner_problem.terminal_groups, steiner_problem.roots, group_id):
            terminal_out = out_arcs.get(t, ())
            if terminal_out:
                left_hand_side = sum(f[group_id, t, a] for a in terminal_out)
                model.addConstr(left_hand_side == 0, name="flow_3")

    return model, f


def add_optional_flow_constraints(
    model,
    steiner_problem: 'SteinerProblem',
    y2: Dict,
    connection_vars: Dict,
    *,
    add_variable=None,
) -> Tuple[hp.HighsModel, Dict]:
    """
    Flow constraints where terminal connectivity is optional.

    For each non-root terminal t in group k, *connection_vars[(k, t)]* is a binary
    variable that is 1 when the terminal is connected and 0 when it is not.
    The flow demand is scaled by this variable so that no flow is required for
    disconnected (penalised) terminals.

    :param y2: per-group arc capacities; budget forests use shared edge variables.
    :param connection_vars: dict (group_id, terminal) -> binary variable
    :param add_variable: continuous variable factory; defaults to HiGHS.
    :return: model with added constraints and flow variable dict f.
    """
    # Continuous flow in [0, 1] — see add_flow_constraints: with integral y2 and
    # connection variables, a feasible continuous unit flow exists iff an
    # integral one does, and f never enters the objective.
    if add_variable is None:
        add_variable = model.addVariable
    linear = getattr(model, "addLConstr", None)
    if linear is not None:
        from gurobipy import GRB, quicksum
    else:
        quicksum = sum
    f = {
        (group_id, t, a): add_variable(0, 1, name=f"f_opt[{group_id},{a}]")
        for group_id, t in connection_vars
        for a in steiner_problem.arcs
    }

    in_arcs, out_arcs = _arc_adjacency(steiner_problem.arcs)

    # Constraint 1: optional flow conservation
    # demand = connection_var at root, -connection_var at terminal, 0 elsewhere
    for v in steiner_problem.nodes:
        arcs_out = out_arcs.get(v, ())
        arcs_in = in_arcs.get(v, ())
        for (group_id, t), c in connection_vars.items():
            if v == steiner_problem.roots[group_id]:
                demand = c
            elif v == t:
                demand = -c
            else:
                # demand = 0 (flow conservation); skip when node has no arcs
                if not arcs_out and not arcs_in:
                    continue
                demand = 0

            first_term = quicksum(f[group_id, t, a] for a in arcs_out) if arcs_out else 0
            second_term = quicksum(f[group_id, t, a] for a in arcs_in) if arcs_in else 0
            if linear is None:
                model.addConstr(first_term - second_term == demand)
            else:
                linear(first_term - second_term, GRB.EQUAL, demand)

    # Constraint 2: flow can only use selected arcs
    for group_id, t in connection_vars:
        for a in steiner_problem.arcs:
            if linear is None:
                model.addConstr(f[group_id, t, a] <= y2[group_id, a])
            else:
                linear(f[group_id, t, a], GRB.LESS_EQUAL, y2[group_id, a])

    # Constraint 3: no flow leaving a terminal
    for group_id, t in connection_vars:
        terminal_out = out_arcs.get(t, ())
        if terminal_out:
            model.addConstr(quicksum(f[group_id, t, a] for a in terminal_out) == 0)

    return model, f


def _residual_source_set(residual, source, eps: float) -> Set:
    """Nodes reachable from *source* in residual network *residual* over arcs
    with strictly positive residual capacity (capacity - flow > eps).

    This is the source side S of a minimum cut; the corresponding cut is the set
    of outgoing arcs delta+(S).
    """
    seen = {source}
    stack = [source]
    while stack:
        u = stack.pop()
        for v in residual.successors(u):
            attr = residual[u][v]
            if v not in seen and attr["capacity"] - attr["flow"] > eps:
                seen.add(v)
                stack.append(v)
    return seen


def _residual_sink_set(residual, sink, eps: float) -> Set:
    """Nodes that can reach *sink* in residual network *residual* over arcs with
    strictly positive residual capacity (reverse traversal).

    The back cut is the complement S_bar = V \\ (this set): a second minimum cut
    that hugs the terminal side instead of the root side.
    """
    seen = {sink}
    stack = [sink]
    while stack:
        v = stack.pop()
        for u in residual.predecessors(v):
            attr = residual[u][v]
            if u not in seen and attr["capacity"] - attr["flow"] > eps:
                seen.add(u)
                stack.append(u)
    return seen


def _emit_cuts_for_terminal(group_id_k, group_id_l, t, arc_sets):
    """Emit each distinct violated cut once for this terminal."""
    out = []
    seen_arc_sets: Set = set()
    for cut_arcs in arc_sets:
        key = frozenset(cut_arcs)
        if key in seen_arc_sets:
            continue  # duplicate of an already-emitted cut
        seen_arc_sets.add(key)
        if not cut_arcs:
            logging.warning(
                f"Empty cut for group_k={group_id_k}, group_l={group_id_l}, "
                f"terminal={t}: no arc exists from the root side to the terminal "
                f"side. Forcing z[{group_id_k},{group_id_l}] = 0."
            )
        out.append((group_id_k, group_id_l, cut_arcs))
    return out


def _integral_cut_certificates(csr, group_id_k, tasks, capacities, support,
                               reached, eps, back_cuts):
    """Separate integral candidates using capacity-checked reachability cuts.

    The root's reachable set, disconnected weak components, and complements
    of reverse-reachable sink sets define connectivity cuts. They need not be
    minimum cuts. Explicitly sum their scaled capacities before using them;
    any uncertified terminal stays pending for max-flow (including unusual
    tolerances or creep sums).
    """
    import numpy as np
    from scipy.sparse.csgraph import connected_components

    def cut(side):
        indices = csr.cut_indices(side)
        value = capacities[indices].sum() / FLOW_SCALE
        return value, indices

    root_value, root_indices = cut(reached)
    if back_cuts:
        # SciPy's breadth-first search converts other dtypes on every call.
        reverse = support.T.tocsr().astype(np.float64, copy=False)
        _, labels = connected_components(support, directed=True, connection='weak')
        sizes = np.bincount(labels)
        root_component = labels[np.flatnonzero(reached)[0]]
    component_cuts = {}
    cuts, pending = [], []
    seen = set()

    def emit(group_id_l, indices):
        # Indices are in model order. Only materialize the arcs for new cuts.
        key = (group_id_l, indices.tobytes())
        if key not in seen:
            seen.add(key)
            cuts.append((group_id_k, group_id_l, [csr.arcs[i] for i in indices]))

    for task in tasks:
        group_id_l, terminal, demand = task
        certified = False
        if root_value < demand - eps:
            emit(group_id_l, root_indices)
            certified = True
        if back_cuts:
            component = labels[csr.node_index[terminal]]
            if component != root_component:
                if component not in component_cuts:
                    component_cuts[component] = cut(labels != component)
                value, indices = component_cuts[component]
                if value < demand - eps:
                    emit(group_id_l, indices)
                    certified = True
            # A singleton component is already the reverse-reachable set.
            if sizes[component] > 1:
                side = ~reachable_mask(reverse, csr.node_index[terminal])
                value, indices = cut(side)
                if value < demand - eps:
                    emit(group_id_l, indices)
                    certified = True
        if not certified:
            pending.append(task)
    return cuts, pending


def _group_cuts_scipy(steiner_problem, csr, group_id_k, tasks, y2_vals,
                      eps, back_cuts, threads, integral_cuts=True):
    """Min-cut separation for one source group ``k`` using scipy max-flow.

    ``tasks`` is a list of ``(group_id_l, terminal, z_val)`` to check from
    ``roots[group_id_k]``.  The capacity CSR is built **once** for the whole
    group (capacities depend only on ``k``). Near-integral candidates first
    use capacity-checked reachability cuts. Fractional or uncertified demands
    use per-terminal max-flow, optionally dispatched to a thread pool.
    """
    import numpy as np
    root_k = steiner_problem.roots[group_id_k]
    ni = csr.node_index
    src_idx = ni.get(root_k)
    if src_idx is None:
        return []

    cap = np.fromiter(
        (y2_vals[(group_id_k, a)] + eps for a in csr.arcs),
        dtype=np.float64, count=len(csr.arcs),
    )
    int_csr = csr.build_int_csr(cap)
    # One traversal can certify many terminals, at integer AND fractional
    # nodes. The largest demand makes this safe for every task in the group:
    # each cut separating a reached terminal crosses a sufficiently large arc.
    support = capacity_support(int_csr, max(z for _, _, z in tasks) - eps)
    reached = reachable_mask(support, src_idx)
    max_nested = _nested_cut_rounds()

    def _solve(task):
        group_id_l, t, z_val = task
        sink_idx = ni[t]
        required = z_val - eps
        flow_value, src_side, back_side = min_cut_scipy(
            int_csr, src_idx, sink_idx, required=required, back_cuts=back_cuts,
        )
        if flow_value >= required:
            return []
        cut_idx = csr.cut_indices(src_side)
        cuts = [cut_idx]
        if back_cuts and not np.array_equal(back_side, src_side):
            cuts.append(csr.cut_indices(back_side))
        # Nested cuts raise capacities only, so any further violation also
        # holds for the original values. Only the source cut is used here.
        if max_nested:
            cap_mod = cap.copy()
            for _ in range(max_nested):
                if not cut_idx.size:
                    break
                cap_mod[cut_idx] = np.maximum(cap_mod[cut_idx], 1.0)
                fv, side, _ = min_cut_scipy(
                    csr.build_int_csr(cap_mod), src_idx, sink_idx,
                    required=required, back_cuts=False,
                )
                if fv >= required:
                    break
                cut_idx = csr.cut_indices(side)
                cuts.append(cut_idx)
        return _emit_cuts_for_terminal(
            group_id_k, group_id_l, t, ([csr.arcs[i] for i in cut] for cut in cuts)
        )

    pending = [task for task in tasks if task[1] in ni and not reached[ni[task[1]]]]
    violated = []
    values = cap - eps
    if integral_cuts and pending and np.all(np.abs(values - np.rint(values)) <= 1e-8):
        capacities = np.rint(cap * FLOW_SCALE).astype(np.int64)
        violated, pending = _integral_cut_certificates(
            csr, group_id_k, pending, capacities, support, reached, eps, back_cuts,
        )
    # Share one residual topology across the batch. Keep model arc order,
    # including for back cuts, nested cuts and individual SciPy retries.
    if (_native_cuts is not None and len(pending) >= 8 and max_nested < 2**31 - 1
            and np.all((cap >= 0) & (cap <= 2))):
        tails, heads = csr.tails.tolist(), csr.heads.tolist()
        capacities = np.rint(cap * FLOW_SCALE).astype(np.int32).tolist()
        # Bound temporary cut-index lists on instances with thousands of sinks.
        for offset in range(0, len(pending), 256):
            chunk = pending[offset:offset + 256]
            batches = _native_cuts(
                csr.n, tails, heads, capacities, src_idx,
                [ni[t] for _, t, _ in chunk], [z - eps for _, _, z in chunk],
                FLOW_SCALE, back_cuts, max_nested, min(threads, 8),
            )
            for task, batch in zip(chunk, batches):
                if batch is None:
                    violated.extend(_solve(task))
                elif batch:
                    group_id_l, t, _ = task
                    violated.extend(_emit_cuts_for_terminal(
                        group_id_k, group_id_l, t,
                        ([csr.arcs[i] for i in cut] for cut in batch),
                    ))
        return violated

    if threads > 1 and len(pending) >= _SEP_PARALLEL_MIN_TASKS:
        with ThreadPoolExecutor(max_workers=min(threads, len(pending))) as ex:
            for cuts in ex.map(_solve, pending):
                violated.extend(cuts)
    else:
        for task in pending:
            violated.extend(_solve(task))
    return violated


def _group_cuts_nx(steiner_problem, group_id_k, tasks, y2_vals, eps, back_cuts):
    """networkx fallback min-cut separation for one source group ``k``.

    The capacity digraph is built once per group (was previously rebuilt per
    ``l``) and reused across all terminals.
    """
    root_k = steiner_problem.roots[group_id_k]
    digraph = nx.DiGraph()
    for (u, v) in steiner_problem.arcs:
        digraph.add_edge(u, v, capacity=y2_vals[(group_id_k, (u, v))] + eps)
    node_cuts = steiner_problem.arcs

    violated: List[Tuple[int, int, List[Tuple]]] = []
    for (group_id_l, t, z_val) in tasks:
        if t == root_k:
            continue
        try:
            residual = nx.algorithms.flow.preflow_push(
                # Source-side reachability requires a feasible maximum flow,
                # not the intermediate preflow returned by value_only=True.
                digraph, root_k, t, capacity="capacity", value_only=False
            )
            cut_value = residual.graph["flow_value"]
            sides = [_residual_source_set(residual, root_k, eps)]
            if back_cuts:
                sink_set = _residual_sink_set(residual, t, eps)
                sides.append(set(digraph.nodes) - sink_set)
        except nx.NetworkXError:
            cut_value = 0.0
            sides = [{root_k}]
        if cut_value < z_val - eps:
            arc_sets = ([(u, v) for u, v in node_cuts if u in side and v not in side]
                        for side in sides)
            violated.extend(_emit_cuts_for_terminal(group_id_k, group_id_l, t, arc_sets))
    return violated


def find_violated_cuts_from_values(
    steiner_problem: 'SteinerProblem',
    y2_vals: Dict,
    z_vals: Dict,
    eps: float = 1e-6,
    back_cuts: bool = True,
    threads: int = None,
    integral_cuts: bool = True,
) -> List[Tuple[int, int, List[Tuple]]]:
    """
    Find violated directed cut constraints given pre-extracted variable values.

    This is the core cut-separation routine shared by both the HiGHS and Gurobi
    backends.  It operates on plain value dicts rather than solver-specific
    variable objects, making it solver-agnostic.

    For each pair (group_id_k, group_id_l) with k <= l and for each terminal t
    in terminal_groups[group_id_l], checks whether the directed cut from
    roots[group_id_k] to t is satisfied.  A cut is violated when the minimum
    cut value is strictly less than z[k, l].

    The capacity graph for a fixed source group ``k`` is built **once** and
    reused across every ``l >= k`` and every terminal (it depends only on ``k``).
    Minimum cuts use SciPy or the optional native batch solver, with a
    NetworkX ``preflow_push`` fallback when SciPy is unavailable.

    Two acceleration techniques from Schmidt, Zey & Margot (2021), Sect. 4.1 are
    applied: *creep flows* (the ``eps`` added to each arc capacity, which biases
    the minimum cut towards cutting few arcs) and, when ``back_cuts`` is set, the
    *back cut* — the second minimum cut on the terminal side, added alongside the
    usual root-side cut. Integer candidates may instead use capacity-checked
    reachability certificates. For demands still needing maximum flow, the
    scipy path additionally emits *nested cuts*
    (Koch & Martin 1998): for each violated terminal the cut arcs are saturated
    and the max-flow re-run, yielding up to ``STEINERPY_NESTED_CUTS`` further
    violated cuts per separation round (see :func:`_nested_cut_rounds`).

    :param steiner_problem: SteinerProblem-object.
    :param y2_vals: per-group arc values {(group_id, arc): float}.
    :param z_vals: connectivity variable values {(k, l): float}.
    :param eps: numerical tolerance / creep-flow added to each arc capacity.
    :param back_cuts: also emit the terminal-side (back) minimum cut.
    :param threads: separation worker threads (``None`` -> auto).
    :param integral_cuts: allow reachability certificates for near-integral
        values. LP separation disables these to retain minimum
        cuts there, including when the node relaxation happens to be integral.
    :return: list of (group_id_k, group_id_l, cut_arcs) for each violated cut.
    """
    # No terminals → nothing to check
    if len(steiner_problem.terminal_groups[0]) == 0:
        return []

    group_indices = range(len(steiner_problem.terminal_groups))
    nthreads = _sep_thread_count() if threads is None else max(1, int(threads))
    use_scipy = HAS_SCIPY
    csr = get_arc_csr(steiner_problem) if use_scipy else None

    violated_cuts: List[Tuple[int, int, List[Tuple]]] = []
    for group_id_k in group_indices:
        root_k = steiner_problem.roots[group_id_k]
        # Collect the (l, terminal, z) tasks for this source group.
        tasks: List[Tuple[int, object, float]] = []
        for group_id_l in range(group_id_k, len(steiner_problem.terminal_groups)):
            z_val = z_vals[(group_id_k, group_id_l)]
            if z_val < eps:
                continue  # z = 0 -> no connectivity required for this pair
            for t in steiner_problem.terminal_groups[group_id_l]:
                if t == root_k:
                    continue
                tasks.append((group_id_l, t, z_val))
        if not tasks:
            continue

        if use_scipy:
            violated_cuts.extend(_group_cuts_scipy(
                steiner_problem, csr, group_id_k, tasks, y2_vals,
                eps, back_cuts, nthreads, integral_cuts,
            ))
        else:
            violated_cuts.extend(_group_cuts_nx(
                steiner_problem, group_id_k, tasks, y2_vals, eps, back_cuts,
            ))

    return violated_cuts


def find_violated_cuts(
    steiner_problem: 'SteinerProblem',
    y2: Dict,
    z: Dict,
    model: hp.HighsModel,
    eps: float = 1e-6,
    back_cuts: bool = True,
    integral_cuts: bool = True,
) -> List[Tuple[int, int, List[Tuple]]]:
    """
    Find violated directed cut constraints for the current HiGHS LP/MIP solution.

    Reads variable values from the HiGHS model and delegates to
    :func:`find_violated_cuts_from_values`.

    :param steiner_problem: SteinerProblem-object.
    :param y2: per-group arc variables {(group_id, arc): var}.
    :param z: connectivity variables {(k, l): var}.
    :param model: HiGHS model (used to read current variable values).
    :param eps: numerical tolerance / creep-flow added to each arc capacity.
    :param back_cuts: also emit the terminal-side (back) minimum cut.
    :param integral_cuts: allow integer certificates (disabled during the LP phase).
    :return: list of (group_id_k, group_id_l, cut_arcs) for each violated cut.
    """
    group_indices = range(len(steiner_problem.terminal_groups))
    # One bulk solution read instead of O(|groups| * |arcs|) variableValue calls.
    try:
        col_value = model.getSolution().col_value
        y2_vals = {(group_id, a): col_value[y2[(group_id, a)].index]
                   for group_id in group_indices for a in steiner_problem.arcs}
        z_vals = {key: col_value[var.index] for key, var in z.items()}
    except Exception:  # pragma: no cover - defensive fallback
        y2_vals = {(group_id, a): model.variableValue(y2[(group_id, a)])
                   for group_id in group_indices for a in steiner_problem.arcs}
        z_vals = {key: model.variableValue(var) for key, var in z.items()}
    return find_violated_cuts_from_values(
        steiner_problem, y2_vals, z_vals, eps, back_cuts,
        threads=_sep_thread_count(getattr(model, "_steinerpy_threads", 1)),
        integral_cuts=integral_cuts,
    )


def build_model(steiner_problem: 'SteinerProblem', time_limit: float = 300, logfile: str = "", threads=None) -> Tuple[hp.HighsModel, hp.HighsVarType, hp.HighsVarType, hp.HighsVarType, hp.HighsVarType]:
    """
    Returns the deterministic directed model without flow variables.
    Connectivity is enforced lazily via directed cut constraints added during
    solving (see :func:`run_model`).

    :param steiner_problem: SteinerProblem-object.
    :param time_limit: time limit in seconds for the HiGHS model. Default is 300 seconds.
    :param logfile: path to logfile.
    :param threads: HiGHS thread count (see :func:`make_model`).
    :return: (model, x, y1, y2, z) – HiGHS model and decision variables.
    """
    # Create the model
    logging.info("Building the model.")

    model = make_model(time_limit, logfile, threads=threads)

    # Start tracking compilation time
    start_time = time.time()

    # Add structural constraints (no flow variables)
    model, x, y1, y2, z = add_directed_constraints(model, steiner_problem)

    # Add degree constraints if max_degree is specified
    if getattr(steiner_problem, 'max_degree', None) is not None:
        add_degree_constraints(model, steiner_problem, x)

    # Add hop constraint if hop_limit is specified (directed problems)
    if getattr(steiner_problem, 'hop_limit', None) is not None:
        add_hop_constraint(model, steiner_problem, y1)

    # End tracking compilation time
    end_time = time.time()
    compilation_time = end_time - start_time

    logging.info(f"Model built in {compilation_time:.2f} seconds.")

    return model, x, y1, y2, z


def run_model(model: hp.HighsModel, steiner_problem: 'SteinerProblem', x: hp.HighsVarType, y2: Dict, z: Dict, reapply_start=None, return_status: bool = False) -> Tuple:
    """
    Solves the model using an iterative cut-generation (lazy-cut) approach and
    returns the result.

    Instead of adding flow variables and constraints upfront, the solver is run
    repeatedly.  Cuts are first separated on the **LP relaxation** (cheap LP
    re-solves that build up the root cuts, see :func:`_lp_cut_rounds`); then
    integrality is restored and the integer cut loop runs.  After each solve,
    violated directed cut constraints are identified via a minimum-cut
    computation and appended to the model before the next solve.  The process
    terminates when no violated cut is found, guaranteeing that the returned
    solution is feasible.

    :param model: HiGHS model (built by :func:`build_model`).
    :param steiner_problem: SteinerProblem-object.
    :param x: edge selection decision variables.
    :param y2: per-group arc variables {(group_id, arc): var}.
    :param z: connectivity variables {(k, l): var}.
    :param reapply_start: optional zero-argument callable that supplies a MIP
        warm start before each integer solve, after any LP rounds.
    :param return_status: if True, also return the solver status as a fifth
        element -- one of ``"optimal"`` (proven optimal), ``"infeasible"``
        (proven no feasible solution exists), or ``"incomplete"`` (the time
        limit or another non-optimal termination was hit; objective/
        selected_edges, if present, are an unproven incumbent, not a
        confirmed optimum). Default False preserves the historical
        4-element return signature.
    :return: (gap, runtime, objective, selected_edges), or with
             ``return_status=True``, (gap, runtime, objective, selected_edges,
             status).
             Note: *runtime* covers only the iterative solve loop and does not
             include the model compilation time reported by :func:`build_model`.
    """
    logging.info("Started running the model with iterative cut generation.")
    cut_pool = _HighsCutPool(model)
    steiner_problem.cut_stats = cut_pool.stats

    def _ret(gap, runtime, objective, selected_edges, status):
        steiner_problem.cut_stats = cut_pool.stats
        if return_status:
            return gap, runtime, objective, selected_edges, status
        return gap, runtime, objective, selected_edges

    # No edges survive in the (possibly preprocessed) graph: there is no MIP
    # to solve (sum() over an empty edge set is a plain 0, and HiGHS's
    # model.minimize() requires an actual linear-expression object, not a
    # bare int -- passing one crashes deep inside the Python bindings rather
    # than reporting infeasibility). With no edges, feasibility is determined
    # independently for each terminal group: a group needs no connection iff
    # it contains at most one distinct terminal. Isolated nodes belonging to
    # different groups therefore do not make a Steiner forest infeasible.
    if not steiner_problem.edges:
        if all(len(set(group)) <= 1
               for group in steiner_problem.terminal_groups):
            return _ret(0.0, 0.0, 0.0, [], "optimal")
        return _ret(float("inf"), 0.0, float("inf"), [], "infeasible")

    # Use the working graph: reductions and transformations change its costs.
    objective = ObjectiveSpec.from_graph(steiner_problem.graph, steiner_problem.weight)
    objective_expr = sum(x[e] * objective.edge_cost(e) for e in steiner_problem.edges)

    # Bound the *total* cut-generation time. Each model.minimize() is already
    # capped at the model's time_limit, but the loop can add many rounds of cuts,
    # so without a global deadline the wall-clock is unbounded (the same flaw fixed
    # in solve_sap_highs). Read the configured limit, then give each re-solve only
    # the time remaining and stop once it is exhausted.
    _tl = model.getOptionValue("time_limit")
    total_tl = float(_tl[1] if isinstance(_tl, tuple) else _tl)

    start_time = time.time()

    # Phase 1 — root cuts on the LP relaxation.  All columns of the base model
    # are integer, so relax them all and restore afterwards.
    lp_rounds = _lp_cut_rounds()
    if lp_rounds > 0:
        columns = range(model.getNumCol())
        model.setContinuous(columns)
        try:
            for _ in range(lp_rounds):
                remaining = total_tl - (time.time() - start_time)
                if remaining <= 0:
                    break
                model.setOptionValue("time_limit", remaining)
                solve_start = perf_counter()
                _minimize_highs_lp(model, objective_expr)
                cut_pool.record_solve("lp", perf_counter() - solve_start)
                if (model.getModelStatus() != hp.HighsModelStatus.kOptimal
                        or not model.getSolution().value_valid):
                    break
                violated_cuts = find_violated_cuts(
                    steiner_problem, y2, z, model, integral_cuts=False,
                )
                cut_pool.record_separation()
                if not violated_cuts:
                    break
                cut_pool.age_and_purge()
                added = 0
                for group_id_k, group_id_l, cut_arcs in violated_cuts:
                    lhs = sum(y2[(group_id_k, a)] for a in cut_arcs) if cut_arcs else 0
                    signature = (
                        "forest", group_id_k, group_id_l,
                        frozenset(cut_arcs),
                    )
                    added += cut_pool.add(
                        signature,
                        lhs - z[(group_id_k, group_id_l)],
                        0.0,
                    )
                logging.info(f"LP cut phase: added {added} cut(s).")
        finally:
            model.setInteger(columns)

    # Phase 2 — the integer cut loop.
    converged = False
    feasible_incumbent = False
    # ever_solved distinguishes "the time budget ran out before a single MIP
    # solve completed" (e.g. time_limit=0) from a real incumbent: without it,
    # falling through to read the solution or objective below
    # on a never-solved model yields a bogus all-zero "solution" rather than
    # an honest "no result" (see steinerpy#42).
    ever_solved = False
    while True:
        remaining = total_tl - (time.time() - start_time)
        if remaining <= 0:
            break
        model.setOptionValue("time_limit", remaining)
        solve_start = perf_counter()
        _minimize_highs_mip(model, objective_expr, reapply_start)
        cut_pool.record_solve("mip", perf_counter() - solve_start)
        ever_solved = True

        # If the model has no feasible/valid primal (e.g. an objective cutoff or
        # variable fixing has rendered it infeasible), there is nothing to
        # separate cuts from — reading the empty solution would yield spurious
        # "violations" and loop forever.  Stop the cut loop instead of hanging.
        status = model.getModelStatus()
        outcome, has_incumbent = _highs_outcome(model)
        if outcome == "infeasible":
            runtime = time.time() - start_time
            logging.info("Cut loop: model proved infeasible.")
            return _ret(float("inf"), runtime, float("inf"), [], "infeasible")
        if not has_incumbent:
            runtime = time.time() - start_time
            logging.warning(
                "Cut loop stopped early: model status %s with no valid primal "
                "solution; returning no solution.", status,
            )
            return _ret(float("inf"), runtime, float("inf"), [], "incomplete")

        violated_cuts = find_violated_cuts(steiner_problem, y2, z, model)
        cut_pool.record_separation()

        if not violated_cuts:
            # Optimal only if this re-solve proved optimality. A time-limit-
            # interrupted solve can return a connected but suboptimal incumbent
            # with no violated cuts; treating it as converged would falsely report
            # gap 0 (the false-optimal bug fixed in solve_sap_highs).
            converged = status == hp.HighsModelStatus.kOptimal
            feasible_incumbent = True
            break  # feasible w.r.t. all cut constraints

        cut_pool.age_and_purge()

        # Add each violated cut as a new constraint: sum(y2[k,a] for a in cut) >= z[k,l]
        added = 0
        for group_id_k, group_id_l, cut_arcs in violated_cuts:
            lhs = sum(y2[(group_id_k, a)] for a in cut_arcs) if cut_arcs else 0
            signature = (
                "forest", group_id_k, group_id_l, frozenset(cut_arcs)
            )
            added += cut_pool.add(
                signature,
                lhs - z[(group_id_k, group_id_l)],
                0.0,
            )

        logging.info(f"Added {added} violated cut(s), re-solving.")

    runtime = time.time() - start_time
    logging.info(f"Runtime: {runtime:.2f} seconds")

    if not ever_solved or not feasible_incumbent:
        logging.warning(
            "Cut loop: no connectivity-valid incumbent was available when the "
            "solve stopped."
        )
        return _ret(float("inf"), runtime, float("inf"), [], "incomplete")

    value = _solution_value(model)
    selected_edges = [e for e in steiner_problem.edges if value(x[e]) > 0.5]
    objective = model.getObjectiveValue()
    if converged:
        gap = model.getInfo().mip_gap
        result_status = "optimal"
    else:
        # The incumbent passed independent cut separation but optimality was not
        # proved. Do not surface a solver-reported zero gap for a non-optimal
        # termination.
        gap = float("inf")
        result_status = "incomplete"

    steiner_problem.cut_stats = cut_pool.stats
    return _ret(gap, runtime, objective, selected_edges, result_status)


def add_degree_constraints(model: hp.HighsModel, steiner_problem: 'SteinerProblem', x: Dict) -> None:
    """
    Add maximum degree constraints to the model.
    For each node v: sum of x[e] for all edges e incident to v <= max_degree.
    Transformations may supply ``_degree_edges`` to exclude artificial edges.

    :param model: HiGHS model.
    :param steiner_problem: SteinerProblem-object with max_degree attribute.
    :param x: edge selection decision variables.
    """
    max_degree = steiner_problem.max_degree
    for edges in _degree_incidence(steiner_problem).values():
        incident = [x[e] for e in edges]
        if incident:
            model.addConstr(sum(incident) <= max_degree)


def add_hop_constraint(model: hp.HighsModel, steiner_problem: 'SteinerProblem', y1: Dict) -> None:
    """
    Add a hop-limit constraint to the directed model (Rehfeldt 2021, Ch. 5.8).

    The number of arcs in the arborescence equals ``sum(y1[a])``; bounding it by
    ``hop_limit`` enforces ``|A(S)| <= H``.  Used by the hop-constrained directed
    Steiner tree problem (:class:`steinerpy.objects.HopConstrainedSteinerProblem`).
    Transformations may supply ``_hop_arcs`` to count only original arcs.

    :param model: HiGHS model.
    :param steiner_problem: SteinerProblem-object with a ``hop_limit`` attribute.
    :param y1: global arc-selection decision variables.
    """
    counted_arcs = getattr(steiner_problem, '_hop_arcs', steiner_problem.arcs)
    arcs = [y1[a] for a in counted_arcs if a in y1]
    if arcs:
        model.addConstr(sum(arcs) <= steiner_problem.hop_limit)


def _build_flow_base(steiner_problem, time_limit, logfile, threads, solver):
    """Share the directed model and variable types for prize and budget flows."""
    if solver == "gurobi":
        model, x, y1, y2, z = build_model_gurobi(
            steiner_problem, time_limit, logfile, threads=threads
        )
        from gurobipy import GRB

        def add_binary(name):
            return model.addVar(vtype=GRB.BINARY, name=name)

        add_flow = model.addVar
    elif solver == "highs":
        model, x, y1, y2, z = build_model(
            steiner_problem, time_limit, logfile, threads=threads
        )

        def add_binary(name):
            return model.addVariable(0, 1, type=hp.HighsVarType.kInteger, name=name)

        add_flow = model.addVariable
    else:
        raise ValueError(f"Unknown solver '{solver}'. Choose 'highs' or 'gurobi'.")
    return model, x, y1, y2, z, add_binary, add_flow


def build_prize_collecting_model(
    steiner_problem: 'PrizeCollectingProblem', time_limit: float = 300,
    logfile: str = "", threads=None, *, solver="highs",
) -> Tuple:
    """Build the penalty model with explicit terminal flows on HiGHS or Gurobi."""
    model, x, y1, y2, z, add_binary, add_flow = _build_flow_base(
        steiner_problem, time_limit, logfile, threads, solver
    )
    model, f = add_flow_constraints(model, steiner_problem, z, y2, add_variable=add_flow)
    node_vars = {node: add_binary(f"node[{node}]") for node in steiner_problem.nodes}
    penalty_vars = {
        (group_id, terminal): add_binary(f"penalty[{group_id},{terminal}]")
        for group_id, group in enumerate(steiner_problem.terminal_groups)
        for terminal in group
    }
    add_prize_collecting_constraints(model, steiner_problem, node_vars, penalty_vars, y1)
    _connect_prize_nodes(model, steiner_problem, x, node_vars, add_flow)
    if solver == "gurobi":
        model.update()
    return model, x, y1, y2, z, f, node_vars, penalty_vars


def _connect_prize_nodes(model, problem, x, node_vars, add_flow):
    """A disconnected cycle can collect prizes without carrying terminal flow."""
    prizes = {n for n in problem.steiner_points if problem.node_prizes.get(n, 0) > 0}
    if not prizes:
        return
    # Terminals already connect to a root. Send one unit to each additional prize.
    flow = {}
    for arc in problem.arcs:
        if arc[1] in problem.steiner_points:
            edge = arc if arc in x else arc[::-1]
            flow[arc] = add_flow(0, len(prizes), name=f"prize_flow[{arc}]")
            model.addConstr(flow[arc] <= len(prizes) * x[edge])
    incoming, outgoing = _arc_adjacency(flow)
    for node in problem.nodes:
        if node in problem.steiner_points:
            received = sum(flow[a] for a in incoming.get(node, ()))
            sent = sum(flow[a] for a in outgoing.get(node, ()))
            if node in prizes:
                model.addConstr(received - sent >= node_vars[node])
            elif node in incoming or node in outgoing:
                model.addConstr(received >= sent)


def add_prize_collecting_constraints(model, steiner_problem: 'PrizeCollectingProblem',
                                     node_vars: Dict, penalty_vars: Dict, y1: Dict):
    """
    Add prize collecting specific constraints to the base model.
    """
    group_indices = range(len(steiner_problem.terminal_groups))
    in_arcs, out_arcs = _arc_adjacency(steiner_problem.arcs)

    for node in steiner_problem.nodes:
        if node not in steiner_problem.steiner_points:
            continue
        incident_arcs = [y1[arc] for arc in in_arcs.get(node, ())]
        incident_arcs += [y1[arc] for arc in out_arcs.get(node, ())]
        model.addConstr(node_vars[node] <= sum(incident_arcs))

    # Constraint: Terminal connection or penalty
    for group_id in group_indices:
        # Treat the root of each group as connected by definition to avoid
        # forcing a penalty solely due to indegree 0 in the base model.
        group_root = getattr(steiner_problem, "roots", None)
        group_root = group_root[group_id] if group_root is not None else None
        for terminal in steiner_problem.terminal_groups[group_id]:
            # Terminal is either connected (in tree) or we pay penalty
            if group_root is not None and terminal == group_root:
                # Root is considered connected, even if it has indegree 0
                is_connected = 1
            else:
                is_connected = sum(y1[arc] for arc in in_arcs.get(terminal, ()))
            model.addConstr(is_connected + penalty_vars[(group_id, terminal)] >= 1)
    
    # Optional: Budget constraint on total penalties
    if hasattr(steiner_problem, 'penalty_budget') and steiner_problem.penalty_budget is not None:
        total_penalties = sum(penalty_vars.values())
        model.addConstr(total_penalties <= steiner_problem.penalty_budget)


def _minimize_flow_model(model, objective, solver, reapply_start):
    """Submit a start after setting the objective and check for an incumbent."""
    if solver == "gurobi":
        from gurobipy import GRB

        model.setObjective(objective, GRB.MINIMIZE)
        if reapply_start is not None:
            reapply_start()
        model.optimize()
        runtime = model.Runtime
        status, has_incumbent = _gurobi_outcome(model, GRB)
    elif solver == "highs":
        _minimize_highs_mip(model, objective, reapply_start)
        runtime = model.getRunTime()
        status, has_incumbent = _highs_outcome(model)
    else:
        raise ValueError(f"Unknown solver '{solver}'. Choose 'highs' or 'gurobi'.")
    logging.info(f"Runtime: {runtime:.2f} seconds")
    return runtime, status, has_incumbent


def run_prize_collecting_model(
    model,
    steiner_problem: 'PrizeCollectingProblem',
    x: Dict,
    node_vars: Dict,
    penalty_vars: Dict,
    return_status: bool = False,
    *, solver="highs", reapply_start=None,
) -> Tuple:
    """
    Solve prize collecting model and extract solution.
    """
    logging.info("Started running the prize collecting model...")
    
    coefficients = ObjectiveSpec.from_prizes(
        steiner_problem.graph, steiner_problem.node_prizes, steiner_problem.weight,
        penalty_cost=getattr(steiner_problem, 'penalty_cost', 1000),
    )
    objective_expr = sum(
        x[e] * coefficients.edge_cost(e) for e in steiner_problem.edges
    )

    for node in steiner_problem.nodes:
        cost = coefficients.node_costs.get(node, 0)
        if cost:
            objective_expr += node_vars[node] * cost
    
    # Add penalty costs
    penalty_cost = coefficients.penalty_cost
    for penalty_var in penalty_vars.values():
        objective_expr += penalty_var * penalty_cost
    
    def _ret(gap, runtime, objective, selected_edges, selected_nodes, penalties,
             status):
        result = (gap, runtime, objective, selected_edges, selected_nodes, penalties)
        return result + (status,) if return_status else result

    runtime, status, has_incumbent = _minimize_flow_model(
        model, objective_expr, solver, reapply_start
    )
    if not has_incumbent:
        return _ret(float("inf"), runtime, float("inf"), [], [], {}, status)
    
    # Extract solution
    value = _solution_value(model, solver)
    selected_edges = [e for e in steiner_problem.edges if value(x[e]) > 0.5]
    selected_nodes = [node for node in steiner_problem.nodes if value(node_vars[node]) > 0.5]
    
    penalties = {}
    penalized_terminals = set()
    for (group_id, terminal), var in penalty_vars.items():
        var_value = value(var)
        if var_value > 0.5:
            penalized_terminals.add((group_id, terminal))
            penalties[f"group_{group_id}_{terminal}"] = penalty_cost * var_value

    selected_graph = _selection_graph(steiner_problem, selected_edges)
    roots = set(steiner_problem.roots)
    reachable = set(roots)
    for root in roots:
        reachable.update(nx.descendants(selected_graph, root))
    nodes_connected = reachable.issuperset(selected_nodes)
    candidate_valid = _groups_reachable(
        steiner_problem, selected_edges, penalized_terminals
    )
    candidate_valid = candidate_valid and nodes_connected
    if not candidate_valid:
        logging.warning(
            "Prize-collecting solve returned an invalid incumbent; discarding it."
        )
        return _ret(
            float("inf"), runtime, float("inf"), [], [], {}, "incomplete"
        )
    
    gap = float("inf")
    if status == "optimal":
        gap = model.MIPGap if solver == "gurobi" else model.getInfo().mip_gap
    objective = model.ObjVal if solver == "gurobi" else model.getObjectiveValue()

    return _ret(gap, runtime, objective, selected_edges, selected_nodes,
                penalties, status)


def build_budget_model(
    steiner_problem: 'BaseSteinerProblem', time_limit: float = 300,
    logfile: str = "", threads=None, *, solver="highs",
) -> Tuple:
    """
    Build a budget-constrained Steiner model.
    Objective: maximize connected terminals (minimize unconnected terminals).
    Constraint: total edge cost <= budget.

    :param steiner_problem: SteinerProblem-object with a ``budget`` attribute.
    :param time_limit: time limit in seconds.
    :param logfile: path to logfile.
    :param threads: HiGHS thread count (see :func:`make_model`).
    :param solver: ``highs`` or ``gurobi``; both use the same optional flows.
    :return: solver model and decision variables.
    """
    model, x, y1, y2, z, add_binary, add_flow = _build_flow_base(
        steiner_problem, time_limit, logfile, threads, solver
    )
    group_indices = range(len(steiner_problem.terminal_groups))

    # Terminal penalty variables (1 if terminal is NOT connected)
    # and connection variables (1 if terminal IS connected)
    penalty_vars = {}
    connection_vars = {}
    for group_id in group_indices:
        group_root = steiner_problem.roots[group_id]
        for terminal in steiner_problem.terminal_groups[group_id]:
            if terminal == group_root:
                # Root is always connected; no penalty variable needed
                continue
            penalty_vars[(group_id, terminal)] = add_binary(
                f"penalty[{group_id},{terminal}]"
            )
            connection_vars[(group_id, terminal)] = add_binary(
                f"conn[{group_id},{terminal}]"
            )
            # Exactly one of connected or penalised
            model.addConstr(connection_vars[(group_id, terminal)] + penalty_vars[(group_id, terminal)] == 1)

    # Each requirement starts at its own root; shared undirected edges can carry
    # its flow in either direction, independently of the forest's orientation.
    capacities = {
        (group_id, arc): x[arc if arc in x else arc[::-1]]
        for group_id in group_indices
        for arc in steiner_problem.arcs
    }
    model, f = add_optional_flow_constraints(
        model, steiner_problem, capacities, connection_vars, add_variable=add_flow
    )

    # Budget constraint: total edge cost <= budget. Skip when the graph has no
    # edges: an empty edge set trivially respects any non-negative budget (cost
    # 0), but `sum(... for e in steiner_problem.edges)` over an empty generator
    # collapses to the plain Python int 0, so `0 <= budget` evaluates eagerly to
    # a bool instead of building a HighsExpr -- highspy's addConstr
    # unconditionally reads `expr.bounds`, raising
    # AttributeError: 'bool' object has no attribute 'bounds'.
    budget_costs = getattr(steiner_problem, '_budget_edge_costs', None)
    if budget_costs is None:
        budget_costs = {e: steiner_problem.graph.edges[e].get(steiner_problem.weight, 1)
                        for e in steiner_problem.edges}
    if budget_costs and solver == "gurobi":
        from gurobipy import GRB, LinExpr

        model.addLConstr(
            LinExpr(list(budget_costs.values()), [x[e] for e in budget_costs]),
            GRB.LESS_EQUAL, steiner_problem.budget,
        )
    elif budget_costs:
        model.addConstr(
            sum(
                x[e] * cost for e, cost in budget_costs.items()
            )
            <= steiner_problem.budget
        )

    return model, x, y1, y2, z, f, penalty_vars


def run_budget_model(model, steiner_problem: 'BaseSteinerProblem',
                     x: Dict, penalty_vars: Dict,
                     return_status: bool = False, *, solver="highs",
                     reapply_start=None) -> Tuple:
    """
    Solve budget-constrained model: minimize number of unconnected terminals.

    :param model: HiGHS or Gurobi model.
    :param steiner_problem: SteinerProblem-object with a ``budget`` attribute.
    :param x: edge selection variables.
    :param penalty_vars: terminal penalty variables.
    :param solver: backend used to build the model, default ``highs``.
    :param reapply_start: optional callable to seed the MIP after setting its objective.
    :return: gap, runtime, connected_count, selected_edges, penalties.
    """
    logging.info("Started running the budget-constrained model...")

    def _ret(gap, runtime, connected_count, selected_edges, penalties, status):
        result = (gap, runtime, connected_count, selected_edges, penalties)
        return result + (status,) if return_status else result

    # A budget instance with only group roots has a constant-zero objective and
    # needs no solve (passing a Python 0 to highspy.minimize crashes).
    if not penalty_vars:
        total_terminals = sum(len(g) for g in steiner_problem.terminal_groups)
        return _ret(0.0, 0.0, total_terminals, [], {}, "optimal")

    runtime, status, has_incumbent = _minimize_flow_model(
        model, sum(penalty_vars.values()), solver, reapply_start
    )
    if not has_incumbent:
        return _ret(float("inf"), runtime, 0, [], {}, status)

    value = _solution_value(model, solver)
    selected_edges = [e for e in steiner_problem.edges if value(x[e]) > 0.5]

    penalties = {}
    penalized_terminals = set()
    for (group_id, terminal), var in penalty_vars.items():
        if value(var) > 0.5:
            penalized_terminals.add((group_id, terminal))
            penalties[f"group_{group_id}_{terminal}"] = 1

    budget_costs = getattr(steiner_problem, '_budget_edge_costs', None)
    edge_cost = sum(
        budget_costs.get(e, 0) if budget_costs is not None else
        steiner_problem.graph.edges[e].get(steiner_problem.weight, 1) for e in selected_edges)
    degree_ok = True
    if getattr(steiner_problem, "max_degree", None) is not None:
        selected = set(selected_edges)
        degree_ok = all(
            sum(edge in selected for edge in edges) <= steiner_problem.max_degree
            for edges in _degree_incidence(steiner_problem).values()
        )
    candidate_valid = edge_cost <= steiner_problem.budget + 1e-7
    candidate_valid = candidate_valid and degree_ok
    if getattr(steiner_problem, "hop_limit", None) is not None:
        counted_arcs = set(getattr(steiner_problem, '_hop_arcs', selected_edges))
        candidate_valid = (
            candidate_valid and sum(e in counted_arcs for e in selected_edges)
            <= steiner_problem.hop_limit
        )
    candidate_valid = candidate_valid and _groups_reachable(
        steiner_problem, selected_edges, penalized_terminals
    )
    if not candidate_valid:
        logging.warning(
            "Budget-constrained solve returned an invalid incumbent; "
            "discarding it."
        )
        return _ret(float("inf"), runtime, 0, [], {}, "incomplete")

    total_terminals = sum(len(g) for g in steiner_problem.terminal_groups)
    connected_count = total_terminals - len(penalties)

    gap = float("inf")
    if status == "optimal":
        gap = model.MIPGap if solver == "gurobi" else model.getInfo().mip_gap

    return _ret(gap, runtime, connected_count, selected_edges, penalties, status)


# ---------------------------------------------------------------------------
# Gurobi backend (optional – requires gurobipy and a valid Gurobi license)
# ---------------------------------------------------------------------------

def _check_gurobipy() -> None:
    """Raise a clear ImportError when gurobipy is not installed."""
    try:
        import gurobipy  # noqa: F401
    except ImportError:
        raise ImportError(
            "gurobipy is not installed or no valid Gurobi license was found. "
            "Install gurobipy and obtain a license to use solver='gurobi'."
        )


def _large_directed_tree(problem):
    from .objects import DirectedSteinerProblem

    return (
        type(problem) is DirectedSteinerProblem
        and not hasattr(problem, "_degree_arc_groups")  # compiled group view
        and problem._da_eligible()
        and len(set(problem.terminal_groups[0])) > 256
    )


def build_model_gurobi(
    steiner_problem: 'SteinerProblem',
    time_limit: float = 300,
    logfile: str = "",
    threads=None,
) -> Tuple:
    """
    Build the cut-based Steiner model using Gurobi.

    Mirrors :func:`build_model` but creates a ``gurobipy.Model`` instead of a
    HiGHS model.  Connectivity is enforced lazily inside
    :func:`run_model_gurobi` via a branch-and-cut callback, so no flow
    variables are added here.

    :param steiner_problem: SteinerProblem-object.
    :param time_limit: time limit in seconds.
    :param logfile: path to a Gurobi log file (empty string = no file).
    :return: (model, x, y1, y2, z) – Gurobi model and decision variables.
    """
    _check_gurobipy()
    import gurobipy as gp
    from gurobipy import GRB

    logging.info("Building the Gurobi model.")
    start_time = time.time()

    env = gp.Env(empty=True)
    env.setParam("OutputFlag", 0)
    env.setParam("TimeLimit", time_limit)
    _gthreads = _resolve_threads(threads)
    if _gthreads > 0:
        env.setParam("Threads", _gthreads)
    if logfile:
        env.setParam("LogFile", logfile)
    env.start()
    model = gp.Model(env=env)

    # Sets
    group_indices = range(len(steiner_problem.terminal_groups))
    k_indices = [(k, l) for k in group_indices for l in group_indices if l >= k]
    in_arcs, out_arcs = _arc_adjacency(steiner_problem.arcs)

    # Decision variables
    x = {e: model.addVar(vtype=GRB.BINARY, name=f"x[{e}]")
         for e in steiner_problem.edges}
    compact = _large_directed_tree(steiner_problem)
    if compact:
        # A single arborescence uses each selected directed edge in its
        # only group. Preserve all three lookup conventions for callbacks.
        y1 = x.copy()
        y2 = {(0, a): var for a, var in x.items()}
    else:
        y1 = {a: model.addVar(vtype=GRB.BINARY, name=f"y1[{a}]")
              for a in steiner_problem.arcs}
        y2 = {(group_id, a): model.addVar(vtype=GRB.BINARY, name=f"y2[{group_id},{a}]")
              for group_id in group_indices for a in steiner_problem.arcs}
    z = {(k, l): model.addVar(vtype=GRB.BINARY, name=f"z[{k},{l}]")
         for k, l in k_indices}

    model.update()

    # Constraint 1: connection between y2 and y1
    if not compact:
        for group_id in group_indices:
            for a in steiner_problem.arcs:
                model.addLConstr(y2[group_id, a], GRB.LESS_EQUAL, y1[a])

    # Constraint 2: indegree of each vertex cannot exceed 1
    for v in steiner_problem.nodes:
        incoming = [y1[a] for a in in_arcs.get(v, ())]
        if incoming:
            model.addLConstr(gp.quicksum(incoming), GRB.LESS_EQUAL, 1)

    # Constraint 3: connection between y1 and x
    # (v, u) in y1 but not in x means the reverse direction is only a
    # synthesized arc for an undirected edge (see the HiGHS builder above for
    # the full explanation); a genuine independent edge/arc in x must not be
    # bundled with (u, v)'s cost variable. Equality (not merely <=) ties x to
    # actual usage: with only "<=" a zero-cost edge is free to flip x to 1
    # without being used by y1 at all (see the HiGHS builder's own Constraint
    # 3 and https://github.com/berendmarkhorst/SteinerPy/pull/42).
    if not compact:
        for u, v in steiner_problem.edges:
            if (v, u) in y1 and (v, u) not in x:
                model.addLConstr(y1[u, v] + y1[v, u], GRB.EQUAL, x[u, v])
            else:
                model.addLConstr(y1[u, v], GRB.EQUAL, x[u, v])

    # Constraint 4: enforce terminal group rooted at one root
    for group_id_k in group_indices:
        model.addConstr(
            gp.quicksum(z[group_id_l, group_id_k]
                        for group_id_l in group_indices if group_id_l <= group_id_k) == 1
        )

    # Constraint 5: enforce one root per arborescence
    for group_id_k in group_indices:
        for group_id_l in group_indices:
            if group_id_l > group_id_k:
                model.addConstr(z[group_id_k, group_id_k] >= z[group_id_k, group_id_l])

    # Constraint 6: terminals in T^{1...k-1} cannot attach to root r_k
    for group_id_k in group_indices:
        for t in get_terminal_groups_until_k(steiner_problem.terminal_groups, group_id_k):
            incoming = [y2[group_id_k, a] for a in in_arcs.get(t, ())]
            if incoming:
                model.addConstr(gp.quicksum(incoming) == 0)

    # Constraint 7: indegree at most outdegree for Steiner points
    # See the HiGHS build_model's own Constraint 7 for why this iterates
    # steiner_problem.nodes rather than steiner_points' raw `set` order.
    for v in steiner_problem.nodes:
        if v not in steiner_problem.steiner_points:
            continue
        entering = [y1[a] for a in in_arcs.get(v, ())]
        leaving = [y1[a] for a in out_arcs.get(v, ())]
        if entering:
            out_sum = gp.quicksum(leaving) if leaving else 0
            model.addLConstr(gp.quicksum(entering), GRB.LESS_EQUAL, out_sum)

    # Constraint 8: indegree at most outdegree per terminal group
    for group_id_k in (() if compact else group_indices):
        # See the HiGHS build_model's own Constraint 8 for why this iterates
        # steiner_problem.nodes in its own order rather than over a `set`.
        excluded = set(terminal_groups_without_root(
            steiner_problem.terminal_groups, steiner_problem.roots, group_id_k
        ))
        for v in steiner_problem.nodes:
            if v in excluded:
                continue
            entering = [y2[group_id_k, a] for a in in_arcs.get(v, ())]
            leaving = [y2[group_id_k, a] for a in out_arcs.get(v, ())]
            if entering:
                out_sum = gp.quicksum(leaving) if leaving else 0
                model.addLConstr(gp.quicksum(entering), GRB.LESS_EQUAL, out_sum)

    # Constraint 9: connect y2 and z
    for group_id_k in group_indices:
        for group_id_l in group_indices:
            if group_id_l > group_id_k:
                incoming = [y2[group_id_k, a]
                            for a in in_arcs.get(steiner_problem.roots[group_id_l], ())]
                if incoming:
                    model.addConstr(gp.quicksum(incoming) <= z[group_id_k, group_id_l])

    # Optional degree constraints
    if getattr(steiner_problem, 'max_degree', None) is not None:
        max_degree = steiner_problem.max_degree
        for edges in _degree_incidence(steiner_problem).values():
            incident = [x[e] for e in edges]
            if incident:
                model.addConstr(gp.quicksum(incident) <= max_degree)

    # Optional hop constraint (directed problems, thesis Ch. 5.8)
    if getattr(steiner_problem, 'hop_limit', None) is not None:
        counted_arcs = getattr(steiner_problem, '_hop_arcs', steiner_problem.arcs)
        hop_arcs = [y1[a] for a in counted_arcs if a in y1]
        if hop_arcs:
            model.addConstr(gp.quicksum(hop_arcs) <= steiner_problem.hop_limit)

    model.update()

    compilation_time = time.time() - start_time
    logging.info(f"Gurobi model built in {compilation_time:.2f} seconds.")

    return model, x, y1, y2, z


def _sparse_lazy_cuts(violated, arc_count):
    """Limit dense batches while still rejecting every disconnected incumbent."""
    if sum(len(arcs) for _, _, arcs in violated) <= 4 * arc_count:
        return violated
    sparse = [cut for cut in violated if len(cut[2]) <= 32]
    return sparse or [min(violated, key=lambda cut: len(cut[2]))]


def run_model_gurobi(
    model,
    steiner_problem: 'SteinerProblem',
    x: Dict,
    y2: Dict,
    z: Dict,
    return_status: bool = False,
) -> Tuple:
    """
    Solve the Steiner model using Gurobi with a lazy-cut callback.

    The cut-separation logic (directed minimum cuts) is identical to the HiGHS
    iterative approach in :func:`run_model`, but here the cuts are injected as
    *lazy constraints* inside a branch-and-cut callback, which lets Gurobi
    exploit its full branch-and-bound tree rather than re-solving from scratch.

    :param model: Gurobi model (built by :func:`build_model_gurobi`).
    :param steiner_problem: SteinerProblem-object.
    :param x: edge selection decision variables.
    :param y2: per-group arc variables {(group_id, arc): var}.
    :param z: connectivity variables {(k, l): var}.
    :param return_status: if True, also return the solver status as a fifth
        element -- one of ``"optimal"`` (proven optimal), ``"infeasible"``
        (proven no feasible solution exists), or ``"incomplete"`` (the time
        limit or another non-optimal termination was hit; objective/
        selected_edges, if present, are an unproven incumbent, not a
        confirmed optimum). Default False preserves the historical
        4-element return signature.
    :return: (gap, runtime, objective, selected_edges), or with
             ``return_status=True``, (gap, runtime, objective, selected_edges,
             status).
    """
    _check_gurobipy()
    import gurobipy as gp
    from gurobipy import GRB

    logging.info("Started running the Gurobi model with lazy cut callback.")

    def _ret(gap, runtime, objective, selected_edges, status):
        if return_status:
            return gap, runtime, objective, selected_edges, status
        return gap, runtime, objective, selected_edges

    # See run_model's own guard for the HiGHS backend: with no edges, each
    # terminal group is feasible exactly when it contains at most one
    # distinct terminal. Other isolated graph nodes are irrelevant.
    if not steiner_problem.edges:
        if all(len(set(group)) <= 1
               for group in steiner_problem.terminal_groups):
            return _ret(0.0, 0.0, 0.0, [], "optimal")
        return _ret(float("inf"), 0.0, float("inf"), [], "infeasible")

    # Objective: minimise total edge cost
    objective = ObjectiveSpec.from_graph(steiner_problem.graph, steiner_problem.weight)
    obj = gp.LinExpr(
        [objective.edge_cost(e) for e in steiner_problem.edges],
        [x[e] for e in steiner_problem.edges],
    )
    model.setObjective(obj, GRB.MINIMIZE)

    # Enable lazy constraints
    model.Params.LazyConstraints = 1

    # Hundreds of max-flows per LP node dominated large directed solves.
    # Only user cuts are optional. Always separate incumbents and the final result.
    large_directed = _large_directed_tree(steiner_problem)

    sep_threads = _sep_thread_count(model.Params.Threads)

    def _cut_callback(cb_model, where):
        # Lazy cuts at integer solutions; user cuts at fractional LP nodes.
        if where == GRB.Callback.MIPSOL:
            get_val = cb_model.cbGetSolution
            add_cut = cb_model.cbLazy
            kind = "lazy"
        elif (not large_directed and where == GRB.Callback.MIPNODE
              and cb_model.cbGet(GRB.Callback.MIPNODE_STATUS) == GRB.OPTIMAL):
            get_val = cb_model.cbGetNodeRel
            add_cut = cb_model.cbCut
            kind = "user"
        else:
            return

        # Both callback readers accept whole variable dictionaries.
        violated = find_violated_cuts_from_values(
            steiner_problem, get_val(y2), get_val(z),
            threads=sep_threads,
            integral_cuts=(where == GRB.Callback.MIPSOL),
        )
        if large_directed:
            violated = _sparse_lazy_cuts(violated, len(steiner_problem.arcs))

        for group_id_k, group_id_l, cut_arcs in violated:
            lhs = (
                gp.quicksum(y2[group_id_k, a] for a in cut_arcs)
                if cut_arcs else 0
            )
            add_cut(lhs >= z[group_id_k, group_id_l])

        if violated:
            logging.info(f"Gurobi callback: added {len(violated)} {kind} cut(s).")

    start_time = time.time()
    model.optimize(_cut_callback)
    runtime = time.time() - start_time

    logging.info(f"Gurobi runtime: {runtime:.2f} seconds")

    outcome, has_incumbent = _gurobi_outcome(model, GRB)
    if not has_incumbent:
        # No feasible solution found. Distinguish a proven-infeasible model
        # from one that simply ran out of time before finding any incumbent
        # (e.g. time_limit=0) -- both previously looked identical (an
        # infinite objective), so a probe that merely timed out with no
        # incumbent was silently treated as proof there is no solution.
        if outcome == "infeasible":
            return _ret(float("inf"), runtime, float("inf"), [], "infeasible")
        return _ret(float("inf"), runtime, float("inf"), [], "incomplete")

    x_values = model.getAttr("X", x)
    selected_edges = [e for e in steiner_problem.edges if x_values[e] > 0.5]
    objective = model.ObjVal
    # A callback can be interrupted at the deadline. Independently separate
    # the final incumbent before exposing it; SolCount alone does not certify
    # that every lazy connectivity constraint was processed.
    y2_vals = model.getAttr("X", y2)
    z_vals = model.getAttr("X", z)
    if find_violated_cuts_from_values(steiner_problem, y2_vals, z_vals):
        logging.warning(
            "Gurobi stopped with an incumbent that violates connectivity; "
            "discarding it."
        )
        return _ret(float("inf"), runtime, float("inf"), [], "incomplete")

    if outcome == "optimal":
        gap = model.MIPGap
        status = "optimal"
    else:
        # A finite incumbent exists but optimality wasn't proven (e.g. the
        # time limit was hit): model.MIPGap still reflects Gurobi's best
        # bound, but since it can be optimistic when the lazy connectivity
        # cuts weren't fully separated for unexplored branches, don't report
        # it as a trustworthy gap (mirrors run_model's own gap=inf here).
        gap = float("inf")
        status = "incomplete"

    return _ret(gap, runtime, objective, selected_edges, status)


# ---------------------------------------------------------------------------
# Single-group Steiner-arborescence (SAP) directed-cut solver
# ---------------------------------------------------------------------------
#
# Used by the prize-collecting / MWCSP -> SAP transform path
# (steinerpy.pc_transform). Unlike build_model/run_model, which models an
# *undirected* problem by bidirecting each edge and would double-count a
# bidirected arc's cost (two x-columns per edge), this is a pure arc-based
# directed-cut formulation: one binary x(a) per arc, objective sum c(a) x(a),
# indegree <= 1 per non-root vertex, and connectivity enforced lazily by the same
# minimum-cut separation as the undirected model (find_violated_cuts_from_values
# applied to a single group). It directly implements Formulation 1 (DCut) of both
# Rehfeldt & Koch papers and is exactly the directed setting dual ascent works on,
# so the reduced costs / Steiner cuts / cutoff from dual ascent apply unchanged.


def _sap_indegree_into(view) -> Dict:
    into: Dict = {}
    for a in view.arcs:
        into.setdefault(a[1], []).append(a)
    return into


def solve_sap_highs(view, time_limit: float = 300, logfile: str = "",
                    fixing=None, da_cuts=None, da_ub=None, primal=None,
                    threads=None, return_status: bool = False) -> Tuple:
    """Solve a single-group SAP by HiGHS + iterative directed-cut generation.

    ``view`` is any object exposing ``graph`` (DiGraph), ``arcs``, ``nodes``,
    ``roots`` (``[r']``), ``terminal_groups`` (``[[r', t1', ...]]``) and
    ``weight`` — e.g. a :class:`steinerpy.objects.DirectedSteinerProblem`.

    Optional dual-ascent acceleration (all best-effort): ``fixing`` (a
    :class:`steinerpy.dual_ascent.FixingResult`; its ``fix_y1_arcs`` are fixed to
    0), ``da_cuts`` (triples from :func:`steinerpy.dual_ascent.steiner_cuts`,
    seeded as initial cuts), ``da_ub`` (objective cutoff), and ``primal`` (a list
    of arcs used as a MIP warm start).

    :returns: ``(gap, runtime, objective, selected_arcs)``.
    """
    def _ret(gap, runtime, objective, selected, status):
        result = (gap, runtime, objective, selected)
        return result + (status,) if return_status else result

    model = make_model(time_limit, logfile, threads=threads)
    cut_pool = _HighsCutPool(model)
    view.cut_stats = cut_pool.stats
    arcs = list(view.arcs)
    root = view.roots[0]

    xa = {a: model.addVariable(0, 1, name=f"xa[{a}]") for a in arcs}
    model.setInteger(range(model.getNumCol()))

    # Indegree <= 1 for every non-root vertex (yields an arborescence).
    for v, in_arcs in _sap_indegree_into(view).items():
        if v == root:
            continue
        model.addConstr(sum(xa[a] for a in in_arcs) <= 1)

    # Dual-ascent reduced-cost fixing: arcs in no optimal solution -> 0.
    if fixing is not None:
        for a in getattr(fixing, "fix_y1_arcs", ()):
            if a in xa:
                model.changeColBounds(xa[a].index, 0, 0)

    # Seed the dual-ascent Steiner cuts (sum of entering arcs >= 1).
    if da_cuts:
        for (_k, _l, cut_arcs) in da_cuts:
            terms = [xa[a] for a in cut_arcs if a in xa]
            if terms:
                model.addConstr(sum(terms) >= 1)

    # NOTE: deliberately do NOT pass da_ub to HiGHS as `objective_bound`. Unlike
    # Gurobi's `Params.Cutoff` (a true pruning cutoff), HiGHS treats objective_bound
    # as a termination target inside the cut loop: a loose dual-ascent UB makes a
    # re-solve stop kOptimal at a feasible-but-suboptimal incumbent, which the loop
    # then reports as "proven optimal" (false-optimal bug observed on PCSPG P400).
    # da_ub remains in the signature for backend symmetry and compatibility.

    obj = sum(xa[a] * view.graph.edges[a][view.weight] for a in arcs)

    start = time.time()

    # Phase 1 — root cuts on the LP relaxation (see _lp_cut_rounds).
    lp_rounds = _lp_cut_rounds()
    if lp_rounds > 0:
        columns = range(model.getNumCol())
        model.setContinuous(columns)
        try:
            for _ in range(lp_rounds):
                remaining = time_limit - (time.time() - start)
                if remaining <= 0:
                    break
                model.setOptionValue("time_limit", remaining)
                solve_start = perf_counter()
                _minimize_highs_lp(model, obj)
                cut_pool.record_solve("lp", perf_counter() - solve_start)
                if (model.getModelStatus() != hp.HighsModelStatus.kOptimal
                        or not model.getSolution().value_valid):
                    break
                col_value = model.getSolution().col_value
                xa_vals = {(0, a): col_value[xa[a].index] for a in arcs}
                violated = find_violated_cuts_from_values(
                    view, xa_vals, {(0, 0): 1.0}, integral_cuts=False,
                    threads=_sep_thread_count(_resolve_threads(threads)),
                )
                cut_pool.record_separation()
                if not violated:
                    break
                cut_pool.age_and_purge()
                for (_k, _l, cut_arcs) in violated:
                    if cut_arcs:
                        cut_pool.add(
                            ("sap", frozenset(cut_arcs)),
                            sum(xa[a] for a in cut_arcs),
                            1.0,
                        )
        finally:
            model.setInteger(columns)

    # MIP warm start from the dual-ascent primal (applied after the LP phase,
    # which would otherwise clear it).
    if primal:
        try:
            import numpy as np
            sel = set(primal)
            idx = [xa[a].index for a in arcs]
            val = [1.0 if a in sel else 0.0 for a in arcs]
            model.setSolution(len(idx), np.array(idx, dtype=np.int32),
                              np.array(val, dtype=np.float64))
        except Exception:
            pass

    # Phase 2 — the integer cut loop.
    converged = False
    feasible_incumbent = False
    outcome = "incomplete"
    while True:
        # Bound the *total* cut-generation time, not just each individual re-solve.
        # The loop can add many rounds of Steiner cuts, and each model.minimize()
        # otherwise gets the full time_limit, so the wall-clock was unbounded — it
        # hung on hard instances (e.g. PCSPG P400, where dual ascent fixes nothing
        # and many cut rounds are needed). Give each solve only the time remaining
        # and stop once it is exhausted.
        remaining = time_limit - (time.time() - start)
        if remaining <= 0:
            break
        model.setOptionValue("time_limit", remaining)
        solve_start = perf_counter()
        model.minimize(obj)
        cut_pool.record_solve("mip", perf_counter() - solve_start)
        status = model.getModelStatus()
        outcome, has_incumbent = _highs_outcome(model)
        if not has_incumbent:
            break
        col_value = model.getSolution().col_value
        xa_vals = {(0, a): col_value[xa[a].index] for a in arcs}
        violated = find_violated_cuts_from_values(view, xa_vals, {(0, 0): 1.0})
        cut_pool.record_separation()
        if not violated:
            # Optimal only if this re-solve actually *proved* optimality. A solve
            # interrupted by the (shrinking) time limit can return a connected but
            # suboptimal incumbent with no violated cuts; treating that as converged
            # would stamp a non-optimal tree "proven optimal" (observed on P400).
            converged = status == hp.HighsModelStatus.kOptimal
            feasible_incumbent = True
            break
        # The current solution is optimal only for the still-incomplete
        # relaxation. Once a violated cut is found it is not a feasible SAP
        # incumbent, even if the deadline expires before the next re-solve.
        outcome = "incomplete"
        cut_pool.age_and_purge()
        for (_k, _l, cut_arcs) in violated:
            if cut_arcs:
                cut_pool.add(
                    ("sap", frozenset(cut_arcs)),
                    sum(xa[a] for a in cut_arcs),
                    1.0,
                )
    runtime = time.time() - start

    if feasible_incumbent:
        selected = [a for a in arcs if xa_vals[0, a] > 0.5]
        objective = model.getObjectiveValue()
    else:
        # The last solver values may pre-date connectivity cuts that were just
        # added. Never expose them. A supplied dual-ascent primal is an
        # independently feasible fallback, so validate and use it when possible.
        selected = list(primal or [])
        if selected and not _sap_candidate_feasible(view, selected):
            selected = []
        if selected:
            objective = sum(view.graph.edges[a][view.weight] for a in selected)
            outcome = "incomplete"
        else:
            return _ret(float("inf"), runtime, float("inf"), [], outcome)

    if converged:
        gap = model.getInfo().mip_gap
        result_status = "optimal"
    else:
        # The incumbent is connectivity-valid, but the solver did not prove
        # optimality. Its MIP gap (including a numerical zero) is not an exact
        # certificate for the still-incomplete cut model.
        gap = float("inf")
        result_status = "incomplete"
    view.cut_stats = cut_pool.stats
    return _ret(gap, runtime, objective, selected, result_status)


def _sap_candidate_feasible(view, selected) -> bool:
    """Validate SAP connectivity and the arborescence indegree constraints."""
    chosen = set(selected)
    root = view.roots[0]
    if not chosen.issubset(view.arcs):
        return False
    indegree: Dict = {}
    for u, v in chosen:
        if v == root:
            return False
        indegree[v] = indegree.get(v, 0) + 1
        if indegree[v] > 1:
            return False
    vals = {(0, a): 1.0 if a in chosen else 0.0 for a in view.arcs}
    return not find_violated_cuts_from_values(view, vals, {(0, 0): 1.0})


def solve_sap_gurobi(view, time_limit: float = 300, logfile: str = "",
                     fixing=None, da_cuts=None, da_ub=None, primal=None,
                     threads=None, return_status: bool = False) -> Tuple:
    """Gurobi branch-and-cut counterpart of :func:`solve_sap_highs`.

    Connectivity is separated lazily inside a callback, mirroring
    :func:`run_model_gurobi`.
    """
    def _ret(gap, runtime, objective, selected, status):
        result = (gap, runtime, objective, selected)
        return result + (status,) if return_status else result

    _check_gurobipy()
    import gurobipy as gp
    from gurobipy import GRB

    env = gp.Env(empty=True)
    env.setParam("OutputFlag", 0)
    env.setParam("TimeLimit", time_limit)
    _gthreads = _resolve_threads(threads)
    if _gthreads > 0:
        env.setParam("Threads", _gthreads)
    if logfile:
        env.setParam("LogFile", logfile)
    env.start()
    model = gp.Model(env=env)

    arcs = list(view.arcs)
    root = view.roots[0]
    xa = {a: model.addVar(vtype=GRB.BINARY, name=f"xa[{a}]") for a in arcs}
    model.update()

    for v, in_arcs in _sap_indegree_into(view).items():
        if v == root:
            continue
        model.addLConstr(gp.quicksum(xa[a] for a in in_arcs), GRB.LESS_EQUAL, 1)

    if fixing is not None:
        for a in getattr(fixing, "fix_y1_arcs", ()):
            if a in xa:
                xa[a].UB = 0
    if da_cuts:
        for (_k, _l, cut_arcs) in da_cuts:
            terms = [xa[a] for a in cut_arcs if a in xa]
            if terms:
                model.addConstr(gp.quicksum(terms) >= 1)
    if primal:
        sel = set(primal)
        for a in arcs:
            xa[a].Start = 1.0 if a in sel else 0.0
    if da_ub is not None:
        model.Params.Cutoff = float(da_ub)
    model.update()

    model.setObjective(
        gp.LinExpr([view.graph.edges[a][view.weight] for a in arcs], list(xa.values())),
        GRB.MINIMIZE,
    )
    model.Params.LazyConstraints = 1
    grouped = {(0, a): var for a, var in xa.items()}

    def _cb(cb_model, where):
        # Lazy cuts at integer solutions; user cuts at fractional LP nodes.
        if where == GRB.Callback.MIPSOL:
            get_val = cb_model.cbGetSolution
            add_cut = cb_model.cbLazy
        elif (where == GRB.Callback.MIPNODE
              and cb_model.cbGet(GRB.Callback.MIPNODE_STATUS) == GRB.OPTIMAL):
            get_val = cb_model.cbGetNodeRel
            add_cut = cb_model.cbCut
        else:
            return
        violated = find_violated_cuts_from_values(
            view, get_val(grouped), {(0, 0): 1.0},
            threads=_sep_thread_count(_gthreads),
            integral_cuts=(where == GRB.Callback.MIPSOL),
        )
        for (_k, _l, cut_arcs) in violated:
            if cut_arcs:
                add_cut(gp.quicksum(xa[a] for a in cut_arcs) >= 1)

    start = time.time()
    model.optimize(_cb)
    runtime = time.time() - start

    outcome, has_incumbent = _gurobi_outcome(model, GRB)
    selected = ([a for a, val in model.getAttr("X", xa).items() if val > 0.5]
                if has_incumbent else [])
    candidate_valid = has_incumbent and _sap_candidate_feasible(view, selected)
    if has_incumbent and not candidate_valid:
        selected = []
        outcome = "incomplete"
    if not candidate_valid and primal and _sap_candidate_feasible(view, primal):
        selected = list(primal)
        outcome = "incomplete"
        candidate_valid = True
    if not candidate_valid:
        return _ret(float("inf"), runtime, float("inf"), [], outcome)
    objective = sum(view.graph.edges[a][view.weight] for a in selected)
    gap = model.MIPGap if outcome == "optimal" else float("inf")
    return _ret(gap, runtime, objective, selected, outcome)


# ---------------------------------------------------------------------------
# Max-weight connected subgraph with a vertex-cost budget (MWCSPB) — Ch. 5.6
# ---------------------------------------------------------------------------
#
# Rooted directed model: an arborescence from the (always-selected) root, with one
# binary node[v] per vertex tied to its single entering arc, optional per-positive-node
# connectivity via the existing optional-flow constraints, a vertex-cost budget, and a
# node-weight-maximising objective.  Connectivity is modelled with flow (added upfront)
# rather than lazy cuts, so the identical formulation solves directly on both HiGHS and
# Gurobi.  Mirrors the structure of build_budget_model.


def _undirected_from_arcs(used_arcs: List[Tuple]) -> List[Tuple]:
    """Collapse a list of directed arcs to deduplicated undirected edges."""
    seen: Set = set()
    edges: List[Tuple] = []
    for (u, v) in used_arcs:
        key = frozenset((u, v))
        if key not in seen:
            seen.add(key)
            edges.append((u, v))
    return edges


def _mwcsb_candidate_feasible(
    steiner_problem, selected_edges, selected_nodes
) -> bool:
    chosen = set(selected_nodes)
    root = steiner_problem.roots[0]
    if root not in chosen:
        return False
    if any(u not in chosen or v not in chosen for u, v in selected_edges):
        return False
    selected = nx.Graph()
    selected.add_nodes_from(chosen)
    selected.add_edges_from(selected_edges)
    if not nx.is_connected(selected):
        return False
    spent = sum(steiner_problem.node_costs.get(v, 0) for v in chosen)
    return spent <= steiner_problem.node_budget + 1e-7


def build_mwcsb_model(steiner_problem, time_limit: float = 300, logfile: str = "",
                      threads=None) -> Tuple:
    """Build the HiGHS MWCSPB model (see module note above).

    :param steiner_problem: a :class:`BudgetedMaxWeightConnectedSubgraph` exposing
        ``node_costs``, ``node_budget`` and ``_mwcs_node_weights``.
    :return: ``(model, x, y1, y2, z, node_vars)``.
    """
    model, x, y1, y2, z = build_model(steiner_problem, time_limit, logfile, threads=threads)
    root = steiner_problem.roots[0]

    node_vars = {
        v: model.addVariable(0, 1, type=hp.HighsVarType.kInteger, name=f"node[{v}]")
        for v in steiner_problem.nodes
    }
    # The root is always part of the subgraph; every other selected node has exactly
    # one entering arc, so node[v] equals its indegree in the arborescence.
    in_arcs, _out_arcs = _arc_adjacency(steiner_problem.arcs)
    model.addConstr(node_vars[root] == 1)
    for v in steiner_problem.nodes:
        if v == root:
            continue
        entering = [y1[a] for a in in_arcs.get(v, ())]
        model.addConstr(node_vars[v] == (sum(entering) if entering else 0))

    # Optional reachability for each positive node, scaled by its node variable.
    connection_vars = {
        (0, t): node_vars[t]
        for t in steiner_problem.terminal_groups[0] if t != root
    }
    model, _f = add_optional_flow_constraints(model, steiner_problem, y2, connection_vars)

    # Vertex-cost budget over the whole chosen subgraph.
    node_costs = steiner_problem.node_costs
    model.addConstr(
        sum(node_costs.get(v, 0) * node_vars[v] for v in steiner_problem.nodes)
        <= steiner_problem.node_budget
    )

    return model, x, y1, y2, z, node_vars


def run_mwcsb_model(model, steiner_problem, y1: Dict, node_vars: Dict,
                    return_status: bool = False, *, reapply_start=None) -> Tuple:
    """Solve the HiGHS MWCSPB model and extract the connected subgraph.

    :return: ``(gap, runtime, mwcs_weight, selected_edges, selected_nodes)`` where
        ``mwcs_weight`` is the sum of node weights over the chosen subgraph.
    """
    coefficients = ObjectiveSpec.from_node_weights(
        steiner_problem.graph, steiner_problem._mwcs_node_weights
    )
    objective_expr = sum(
        coefficients.node_costs[v] * node_vars[v] for v in steiner_problem.nodes
    )
    _minimize_highs_mip(model, objective_expr, reapply_start)

    def _ret(gap, runtime, objective, selected_edges, selected_nodes, status):
        result = (gap, runtime, objective, selected_edges, selected_nodes)
        return result + (status,) if return_status else result

    status, has_incumbent = _highs_outcome(model)
    if not has_incumbent:
        return _ret(
            float("inf"), model.getRunTime(), float("-inf"), [], [], status
        )

    value = _solution_value(model)
    selected_nodes = [v for v in steiner_problem.nodes if value(node_vars[v]) > 0.5]
    chosen = set(selected_nodes)
    # The root has no indegree constraint.  An otherwise unused arc entering it may
    # therefore be one in a degenerate optimum, even though its tail is not selected.
    # Such an arc is not part of the node-induced MWCSPB solution.
    used_arcs = [
        a
        for a in steiner_problem.arcs
        if a[0] in chosen and a[1] in chosen
        and value(y1[a]) > 0.5  # noqa: W503
    ]
    selected_edges = _undirected_from_arcs(used_arcs)
    mwcs_weight = coefficients.value(nodes=selected_nodes)
    if not _mwcsb_candidate_feasible(
        steiner_problem, selected_edges, selected_nodes
    ):
        return _ret(
            float("inf"), model.getRunTime(), float("-inf"), [], [],
            "incomplete",
        )

    gap = model.getInfo().mip_gap if status == "optimal" else float("inf")
    return _ret(gap, model.getRunTime(), mwcs_weight, selected_edges,
                selected_nodes, status)


def build_mwcsb_model_gurobi(steiner_problem, time_limit: float = 300, logfile: str = "",
                             threads=None) -> Tuple:
    """Gurobi counterpart of :func:`build_mwcsb_model`."""
    _check_gurobipy()
    import gurobipy as gp

    model, x, y1, y2, z = build_model_gurobi(steiner_problem, time_limit, logfile, threads=threads)
    from gurobipy import GRB
    root = steiner_problem.roots[0]
    non_root = [t for t in steiner_problem.terminal_groups[0] if t != root]

    node_vars = {v: model.addVar(vtype=GRB.BINARY, name=f"node[{v}]")
                 for v in steiner_problem.nodes}
    model.update()

    in_arcs, out_arcs = _arc_adjacency(steiner_problem.arcs)

    model.addConstr(node_vars[root] == 1)
    for v in steiner_problem.nodes:
        if v == root:
            continue
        entering = [y1[a] for a in in_arcs.get(v, ())]
        model.addConstr(node_vars[v] == (gp.quicksum(entering) if entering else 0))

    # Optional flow for each positive node, scaled by its node variable.
    # Continuous in [0, 1]: with integral y2/node_vars each t-block is a unit
    # flow with integral capacities and f never enters the objective.
    f = {(t, a): model.addVar(lb=0.0, ub=1.0, name=f"f[{t},{a}]")
         for t in non_root for a in steiner_problem.arcs}
    model.update()
    for v in steiner_problem.nodes:
        arcs_out = out_arcs.get(v, ())
        arcs_in = in_arcs.get(v, ())
        for t in non_root:
            if v == root:
                demand = node_vars[t]
            elif v == t:
                demand = -node_vars[t]
            else:
                if not arcs_out and not arcs_in:
                    continue
                demand = 0
            model.addLConstr(
                gp.quicksum(f[t, a] for a in arcs_out)
                - gp.quicksum(f[t, a] for a in arcs_in), GRB.EQUAL, demand
            )
    for t in non_root:
        for a in steiner_problem.arcs:
            model.addLConstr(f[t, a], GRB.LESS_EQUAL, y2[0, a])
        terminal_out = out_arcs.get(t, ())
        if terminal_out:
            model.addConstr(gp.quicksum(f[t, a] for a in terminal_out) == 0)

    node_costs = steiner_problem.node_costs
    model.addConstr(
        gp.quicksum(node_costs.get(v, 0) * node_vars[v] for v in steiner_problem.nodes)
        <= steiner_problem.node_budget
    )
    model.update()

    return model, x, y1, y2, z, node_vars


def run_mwcsb_model_gurobi(model, steiner_problem, y1: Dict, node_vars: Dict,
                           return_status: bool = False) -> Tuple:
    """Gurobi counterpart of :func:`run_mwcsb_model`."""
    _check_gurobipy()
    import gurobipy as gp
    from gurobipy import GRB

    coefficients = ObjectiveSpec.from_node_weights(
        steiner_problem.graph, steiner_problem._mwcs_node_weights
    )
    model.setObjective(
        gp.quicksum(
            coefficients.node_costs[v] * node_vars[v] for v in steiner_problem.nodes
        ),
        GRB.MINIMIZE,
    )
    start = time.time()
    model.optimize()
    runtime = time.time() - start

    def _ret(gap, runtime, objective, selected_edges, selected_nodes, status):
        result = (gap, runtime, objective, selected_edges, selected_nodes)
        return result + (status,) if return_status else result

    status, has_incumbent = _gurobi_outcome(model, GRB)
    if not has_incumbent:
        return _ret(float("inf"), runtime, float("-inf"), [], [], status)

    selected_nodes = [v for v in steiner_problem.nodes if node_vars[v].X > 0.5]
    chosen = set(selected_nodes)
    used_arcs = [
        a
        for a in steiner_problem.arcs
        if a[0] in chosen and a[1] in chosen and y1[a].X > 0.5
    ]
    selected_edges = _undirected_from_arcs(used_arcs)
    mwcs_weight = coefficients.value(nodes=selected_nodes)
    if not _mwcsb_candidate_feasible(
        steiner_problem, selected_edges, selected_nodes
    ):
        return _ret(
            float("inf"), runtime, float("-inf"), [], [], "incomplete"
        )

    gap = model.MIPGap if status == "optimal" else float("inf")
    return _ret(gap, runtime, mwcs_weight, selected_edges, selected_nodes, status)
