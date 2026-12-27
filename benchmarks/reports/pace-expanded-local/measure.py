"""Serial, bounded PACE comparisons; solver files are never modified.

Case selection is frozen in selection.json. Wrapper-only instrumentation records
actual composed separator activity. Its checked MST extraction uses ONLY the
returned edges, with no terminal-leaf pruning or induced-graph improvement.
"""

import argparse
import csv
import hashlib
from importlib import metadata
import json
import math
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent
THREAD_ENV = dict(PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0",
                  STEINERPY_THREADS="1", STEINERPY_DW_MAX_TERMINALS="10",
                  STEINERPY_REDUCE_JOBS="1", STEINERPY_ASCENT_JOBS="1",
                  OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                  MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1",
                  VECLIB_MAXIMUM_THREADS="1")
BRANCHES = dict(main="main", memory="codex/heuristic-memory",
                incumbent="codex/heuristic-incumbent", cuts="codex/selected-node-cuts",
                **{"scip-jack": "official historical SCIP-Jack 2.0"})


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def checked_lower(objective, gap, upper):
    """Unknown gap means unknown bound, not an optimality certificate."""
    if math.isnan(gap) or gap < 0:
        raise ValueError("Invalid negative/NaN gap")
    if not math.isfinite(gap):
        return None
    lower = objective - gap * max(1.0, abs(objective))
    if lower > upper + 1e-6:
        raise ValueError("Reported lower bound contradicts published upper bound")
    return lower


def validate_composed(graph, terminals, edges, objective, gap, lower, upper):
    import networkx as nx
    began = time.monotonic()
    if not math.isfinite(objective):
        raise ValueError("Nonfinite objective")
    selected = nx.Graph()
    selected.add_nodes_from(terminals)
    for u, v in edges:
        if not graph.has_edge(u, v) or selected.has_edge(u, v):
            raise ValueError("Invalid or duplicated original edge")
        weight = float(graph[u][v].get("weight", 1))
        if not math.isfinite(weight) or weight < 0:
            raise ValueError("MST diagnostic requires finite nonnegative edge costs")
        selected.add_edge(u, v, weight=weight)
    if not nx.is_connected(selected):
        raise ValueError("Selected edges do not connect all terminals")
    actual = sum(d["weight"] for _, _, d in selected.edges(data=True))
    if not math.isclose(actual, objective, rel_tol=1e-9, abs_tol=1e-6):
        raise ValueError("Original objective mismatch")
    if objective < lower - 1e-6:
        raise ValueError("Objective below published lower bound")
    bound = checked_lower(objective, gap, upper)
    validation_seconds = time.monotonic() - began
    began = time.monotonic()
    # Never use graph.subgraph(selected): that could add unselected edges.
    extracted = nx.minimum_spanning_tree(selected, weight="weight")
    extracted_edges = list(extracted.edges)
    extracted_objective = sum(graph[u][v].get("weight", 1) for u, v in extracted_edges)
    if not nx.is_tree(extracted) or not set(terminals) <= set(extracted):
        raise ValueError("MST extraction is not a terminal-spanning tree")
    if extracted_objective < lower - 1e-6 or extracted_objective > objective + 1e-6:
        raise ValueError("MST objective violates original/reference bounds")
    if bound is not None and bound > extracted_objective + 1e-6:
        raise ValueError("Reported bound exceeds extracted feasible objective")
    adapted_gap = (None if bound is None else
                   max(0.0, (extracted_objective - bound) / max(1.0, abs(extracted_objective))))
    return dict(feasible=True, status="feasible_subgraph",
                reference_optimal=lower == upper and abs(objective - upper) <= 1e-6,
                solver_proven_optimal=gap == 0, reference_ratio=upper / objective,
                raw_is_tree=nx.is_tree(selected), raw_connected=True,
                raw_selected_vertices=len(selected), raw_selected_edges=len(edges),
                reported_lower_bound=bound, raw_validation_seconds=validation_seconds,
                extraction_seconds=time.monotonic() - began,
                extracted_solution_edges=extracted_edges,
                extracted_objective=float(extracted_objective), extracted_gap=adapted_gap,
                extracted_reference_optimal=lower == upper and abs(extracted_objective - upper) <= 1e-6,
                extraction="MST of returned edge subgraph; no leaf pruning")


def install_instrumentation(path):
    from steinerpy._selection_model import SelectionModel
    stats = dict(separator_available=hasattr(SelectionModel, "separate_connectivity"),
                 optimize_calls=0, strengthen_calls=0, separator_calls=0,
                 separator_completed_calls=0, separator_unfinished_call=False,
                 lp_calls=0, lp_completed=0, cuts_added=0,
                 strengthen_seconds=0.0, separator_seconds=0.0)
    write_json(path, stats)

    def wrap(name, counter, elapsed=None):
        original = getattr(SelectionModel, name, None)
        if original is None:
            return

        def measured(self, *args, **kwargs):
            stats[counter] += 1
            if name == "separate_connectivity":
                stats["separator_unfinished_call"] = True
            write_json(path, stats)
            began = time.monotonic()
            try:
                result = original(self, *args, **kwargs)
                if name == "separate_connectivity":
                    stats["cuts_added"] += result
                    stats["separator_completed_calls"] += 1
                    stats["separator_unfinished_call"] = False
                elif name == "_relaxation_values" and result is not None:
                    stats["lp_completed"] += 1
                return result
            finally:
                if elapsed:
                    stats[elapsed] += time.monotonic() - began
                write_json(path, stats)

        setattr(SelectionModel, name, measured)

    wrap("_optimize", "optimize_calls")
    wrap("strengthen_connectivity", "strengthen_calls", "strengthen_seconds")
    wrap("separate_connectivity", "separator_calls", "separator_seconds")
    wrap("_relaxation_values", "lp_calls")


def worker(request_path):
    request = json.loads(Path(request_path).read_text())
    if request["config"] == "scip-jack":
        from scip_worker import run_scip
        run_scip(request_path)
        return
    from benchmarks import pace2018
    if request["config"] == "composition-highs":
        pace2018.validate_solution = validate_composed
        install_instrumentation(Path(request["progress"]).parent / "instrumentation.json")
    else:
        original = pace2018.validate_solution

        def validate(graph, terminals, edges, objective, gap, lower, upper):
            result = original(graph, terminals, edges, objective, gap, lower, upper)
            result["reported_lower_bound"] = checked_lower(objective, gap, upper)
            return result

        pace2018.validate_solution = validate
    pace2018.worker(request_path)


def supervise(checkout, label, suite, config, repeat, case, args, identity):
    import psutil
    directory = args.output / f"{suite}-{case['id']}-{label}-r{repeat}"
    directory.mkdir(parents=True, exist_ok=True)
    result_path = directory / "result.json"
    if result_path.exists():
        previous = json.loads(result_path.read_text())
        if previous["run_identity"] != identity:
            raise ValueError(f"Provenance changed for {directory}")
        return previous
    progress = directory / "progress.json"
    request = dict(case=case, config=config, time_limit=args.time_limit,
                   memory_gb=args.rss_gb, progress=str(progress),
                   scip_binary=str(args.scip_binary) if args.scip_binary else None)
    write_json(directory / "request.json", request)
    env = os.environ.copy()
    env.update(THREAD_ENV, PYTHONPATH=str(checkout))
    command = [sys.executable, str(HERE / "measure.py"), "--worker", str(directory / "request.json")]
    sampled_peak = 0
    native_peak = 0
    reason = None
    start = time.monotonic()
    with (directory / "worker.log").open("w") as log:
        child = subprocess.Popen(command, cwd=directory, env=env, stdout=log, stderr=log,
                                 start_new_session=True)
        monitor = psutil.Process(child.pid)
        while child.poll() is None:
            try:
                rss = monitor.memory_info().rss
                if config == "scip-jack" and progress.exists():
                    checkpoint = json.loads(progress.read_text())
                    native_pid = checkpoint.get("native_pid")
                    if native_pid:
                        try:
                            native_rss = psutil.Process(native_pid).memory_info().rss
                            native_peak = max(native_peak, native_rss)
                            rss += native_rss
                        except psutil.NoSuchProcess:
                            pass
                sampled_peak = max(sampled_peak, rss)
            except psutil.NoSuchProcess:
                pass
            if sampled_peak > args.rss_gb * 1024**3:
                reason = "sampled_rss_limit"
            elif time.monotonic() - start >= args.time_limit:
                reason = "timeout"
            if reason:
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                child.wait()
                break
            time.sleep(0.05)
    elapsed = time.monotonic() - start
    row = json.loads(progress.read_text()) if progress.exists() else dict(case, phase="startup")
    if reason or child.returncode:
        row.update(status=reason or "worker_exit", feasible=False, returncode=child.returncode)
        for key in ("objective", "gap", "solution_edges", "solution_nodes", "reference_ratio",
                    "reference_optimal", "solver_proven_optimal", "extracted_solution_edges",
                    "extracted_objective", "extracted_gap", "extracted_reference_optimal"):
            row.pop(key, None)
    instrumentation = directory / "instrumentation.json"
    if instrumentation.exists():
        row["instrumentation"] = json.loads(instrumentation.read_text())
    row.update(label=label, branch=BRANCHES[label], suite=suite, config=config, repeat=repeat,
               run_identity=identity, wall_seconds=elapsed,
               sampled_peak_rss_mb=sampled_peak / 1024**2,
               peak_rss_mb=max(row.get("peak_rss_mb", 0), row.get("native_peak_rss_mb", 0),
                               row.get("validation_worker_peak_rss_mb", 0), sampled_peak / 1024**2),
               rss_measurement="max(final worker/native ru_maxrss, 50ms live worker-plus-known-native-child RSS)",
               native_sampled_peak_rss_mb=native_peak / 1024**2 if config == "scip-jack" else None,
               rss_guard_gb=args.rss_gb, time_limit=args.time_limit,
               hard_address_space_limit=sys.platform == "linux" and config != "scip-jack",
               threads=1, seed=0)
    row.pop("native_pid", None)
    write_json(result_path, row)
    print(json.dumps({k: row.get(k) for k in ("id", "suite", "label", "repeat", "status", "objective",
                                             "gap", "extracted_objective", "wall_seconds", "peak_rss_mb")}), flush=True)
    return row


def self_check():
    import networkx as nx
    graph = nx.Graph()
    graph.add_weighted_edges_from([(1, 2, 1), (2, 3, 2), (1, 3, 3)])
    edges = list(graph.edges)
    row = validate_composed(graph, [1, 3], edges, 6, 0.5, 3, 3)
    assert not row["raw_is_tree"] and row["extracted_objective"] == 3 and row["extracted_gap"] == 0
    row = validate_composed(graph, [1, 3], edges, 6, math.inf, 3, 3)
    assert row["extracted_gap"] is None and not row["solver_proven_optimal"]
    restricted = nx.Graph()
    restricted.add_weighted_edges_from([(1, 2, 5), (2, 3, 5), (1, 3, 1)])
    row = validate_composed(restricted, [1, 3], [(1, 2), (2, 3)], 10, math.inf, 1, 1)
    assert row["extracted_objective"] == 10  # Omitted cheap edge must remain omitted.
    no_prune = nx.Graph()
    no_prune.add_weighted_edges_from([(1, 2, 1), (1, 3, 1)])
    row = validate_composed(no_prune, [1, 3], list(no_prune.edges), 2, math.inf, 1, 1)
    assert row["extracted_objective"] == 2  # No unannounced optional-leaf pruning.
    for bad_edges, bad_cost, bad_gap in [([(1, 4)], 1, 1), ([(1, 2)], 1, 1),
                                         (edges, 5, 0.5), (edges, 6, 0), (edges, 6, math.nan)]:
        try:
            validate_composed(graph, [1, 3], bad_edges, bad_cost, bad_gap, 3, 3)
        except ValueError:
            continue
        raise AssertionError("Invalid certificate accepted")
    graph[1][2]["weight"] = -1
    try:
        validate_composed(graph, [1, 3], edges, 4, math.inf, 3, 3)
    except ValueError:
        pass
    else:
        raise AssertionError("Negative cost accepted for extraction")
    print("Composed certificate/extraction self-checks passed", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for label in ("main", "memory", "incumbent", "cuts"):
        parser.add_argument(f"--{label}", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scip-binary", type=Path)
    parser.add_argument("--time-limit", type=float, default=30)
    parser.add_argument("--rss-gb", type=float, default=4)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--suite", choices=("heuristic", "exact", "composition"), action="append")
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    selection = json.loads((HERE / "selection.json").read_text())
    packages = {p: metadata.version(p) for p in ("networkx", "numpy", "scipy", "highspy", "psutil")}
    environment = dict(python=sys.version, platform=platform.platform(), machine=platform.machine(),
                       packages=packages, thread_environment=THREAD_ENV,
                       driver_sha256=sha256(__file__), selection_sha256=sha256(HERE / "selection.json"),
                       scip_binary_sha256=sha256(args.scip_binary) if args.scip_binary else None,
                       scip_worker_sha256=sha256(HERE / "scip_worker.py") if args.scip_binary else None)
    write_json(args.output / "environment.json", environment)
    commits = {label: subprocess.check_output(["git", "-C", str(getattr(args, label)),
                                               "rev-parse", "HEAD"], text=True).strip()
               for label in ("main", "memory", "incumbent", "cuts")}
    cases = []
    for entry in selection["cases"]:
        path = args.dataset / f"Track{entry['track']}" / entry["instance"]
        if sha256(path) != entry["sha256"]:
            raise ValueError(f"Input checksum mismatch: {path}")
        manifest_path = args.dataset / f"track{entry['track']}.csv"
        if sha256(manifest_path) != selection["pace_manifest_sha256"][manifest_path.name]:
            raise ValueError("Official reference manifest checksum mismatch")
        with manifest_path.open(newline="") as stream:
            ref = next(r for r in csv.DictReader(stream) if r["paceName"].strip() == entry["instance"])
        bounds = float(ref.get("opt", ref.get("lower"))), float(ref.get("opt", ref.get("upper")))
        if bounds != (entry["reference_lower"], entry["reference_upper"]):
            raise ValueError("Reference changed")
        cases.append(dict(entry, path=str(path.resolve()), instance_sha256=entry["sha256"],
                          dataset="PACE2018", dataset_commit=selection["dataset_commit"]))
    suites = [("heuristic", cases, ["main", "memory", "incumbent"]),
              ("exact", cases, ["main", "scip-jack"] if args.scip_binary else ["main"]),
              ("composition", [c for c in cases if c["id"] in selection["composition_cases"]],
               ["main", "cuts"])]
    rows = []
    for suite, chosen, labels in suites:
        if args.suite and suite not in args.suite:
            continue
        for case in chosen:
            for repeat in range(1, args.repeats + 1):
                for label in labels if repeat % 2 else list(reversed(labels)):
                    while (args.output / "PAUSE").exists():
                        time.sleep(1)
                    checkout = args.main if label == "scip-jack" else getattr(args, label)
                    config = ("scip-jack" if label == "scip-jack" else
                              {"heuristic": "heuristic", "exact": "highs", "composition": "composition-highs"}[suite])
                    identity = dict(environment, source_commit=commits["main" if label == "scip-jack" else label],
                                    config=config, input_sha256=case["sha256"],
                                    time_limit=args.time_limit, rss_gb=args.rss_gb)
                    rows.append(supervise(checkout.resolve(), label, suite, config, repeat,
                                          case, args, identity))
                    write_json(args.output / "results.json", rows)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        worker(sys.argv[2])
    elif sys.argv[1:] == ["--self-check"]:
        self_check()
    else:
        main()
