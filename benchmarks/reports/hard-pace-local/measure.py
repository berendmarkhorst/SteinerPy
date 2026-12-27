"""Matched local branch comparisons; run serially with sampled RSS supervision.

Every worker uses its checkout's existing PACE worker/checker. The supplementary
PC worker uses the same original-edge objective/connectivity checks explicitly.
No installed SteinerPy package is used; PYTHONPATH selects each source checkout.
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


DATASET_COMMIT = "4df73cea9c311faea7d03e6d6bffa8733c34a1aa"
EXPECTED = {
    (3, "instance001.gr"): "57b06e0686347939436566441bedf41e22dd0abee6d48145243ccbe92d2f7fae",
    (1, "instance101.gr"): "f3b57ceb37a9840155986ce81c3b6d1d056749dc68258a17ea0cfd50b3ca0c5c",
}
THREAD_ENV = dict(PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0",
                  STEINERPY_THREADS="1", STEINERPY_DW_MAX_TERMINALS="10",
                  STEINERPY_REDUCE_JOBS="1", STEINERPY_ASCENT_JOBS="1",
                  OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                  MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1",
                  VECLIB_MAXIMUM_THREADS="1")


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pc_worker(request_path):
    request = json.loads(Path(request_path).read_text())
    progress = Path(request["progress"])
    row = dict(request["case"], status="running", phase="imports", feasible=False)
    began = time.monotonic()
    write_json(progress, row)
    try:
        import logging
        import random
        logging.disable(logging.CRITICAL)
        random.seed(0)
        import networkx as nx
        from benchmarks.stp_parser import read_pcspg
        from steinerpy import PrizeCollectingProblem
        graph, prizes = read_pcspg(row["path"])
        row.update(nodes=len(graph), edges=graph.number_of_edges(),
                   terminals=len(prizes), parse_seconds=time.monotonic() - began,
                   phase="construct")
        write_json(progress, row)
        start = time.monotonic()
        problem = PrizeCollectingProblem(
            graph, [[max(prizes, key=prizes.get)]], prizes,
            penalty_cost=0, pc_reduce=False, preprocess=False)
        row.update(preprocess_seconds=time.monotonic() - start, phase="solve")
        write_json(progress, row)
        start = time.monotonic()
        solution = problem.get_solution(exact=False, solver="highs", threads=1,
                                        time_limit=max(0, request["time_limit"] -
                                                       (time.monotonic() - began) - 2))
        edges = list(solution.original_selected_edges)
        nodes = list(solution.selected_nodes)
        tree = nx.Graph()
        tree.add_nodes_from(nodes)
        for u, v in edges:
            if u not in nodes or v not in nodes or not graph.has_edge(u, v) or tree.has_edge(u, v):
                raise ValueError("invalid, duplicated, or unselected-endpoint edge")
            tree.add_edge(u, v)
        if not set(nodes) <= set(graph) or (nodes and not nx.is_tree(tree)):
            raise ValueError("selected nodes are not a connected original tree")
        actual = sum(graph[u][v]["weight"] for u, v in edges) + sum(
            p for v, p in prizes.items() if v not in set(nodes))
        objective, gap = float(solution.objective), float(solution.gap)
        if not math.isfinite(objective) or not math.isclose(actual, objective, abs_tol=1e-6):
            raise ValueError("original objective mismatch")
        if not math.isfinite(gap) or gap < 0:
            raise ValueError("invalid reported gap")
        lower = objective - gap * max(1.0, abs(objective))
        reference = row["reference_upper"]
        if objective < reference - 1e-6 or lower > reference + 1e-6:
            raise ValueError("objective or lower bound contradicts archived exact proof")
        row.update(status="optimal" if objective == reference else "feasible",
                   feasible=True, phase="complete", objective=objective, gap=gap,
                   reference_optimal=objective == reference,
                   solver_proven_optimal=gap == 0, reference_ratio=reference / objective,
                   solution_edges=edges, solution_nodes=nodes,
                   solve_seconds=time.monotonic() - start, solver_seconds=solution.runtime,
                   reported_lower_bound=lower)
    except Exception as error:
        row.update(status="error", error=f"{type(error).__name__}: {error}")
    import resource
    row.update(worker_seconds=time.monotonic() - began,
               peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss /
               (1024**2 if sys.platform == "darwin" else 1024))
    write_json(progress, row)


def pace_case(dataset, track, instance):
    with (dataset / f"track{track}.csv").open(newline="") as stream:
        ref = next(r for r in csv.DictReader(stream) if r["paceName"].strip() == instance)
    path = (dataset / f"Track{track}" / instance).resolve()
    digest = sha256(path)
    expected = EXPECTED[(track, instance)]
    if expected and digest != expected:
        raise ValueError(f"Unexpected checksum for {path}")
    return dict(track=track, instance=instance, path=str(path),
                instance_sha256=digest, dataset="PACE2018", dataset_commit=DATASET_COMMIT,
                reference_lower=float(ref.get("opt", ref.get("lower"))),
                reference_upper=float(ref.get("opt", ref.get("upper"))))


def supervise(checkout, label, suite, config, repeat, case, args):
    import psutil
    name = f"{suite}-{label}-r{repeat}"
    directory = args.output / name
    directory.mkdir(parents=True, exist_ok=True)
    result_path = directory / "result.json"
    if result_path.exists():
        raise ValueError(f"Refusing to overwrite {result_path}; use a fresh output directory")
    commit = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    request = dict(case=case, config=config, time_limit=args.time_limit,
                   memory_gb=args.rss_gb, progress=str(directory / "progress.json"))
    write_json(directory / "request.json", request)
    env = os.environ.copy()
    env.update(THREAD_ENV, PYTHONPATH=str(checkout))
    command = ([sys.executable, str(Path(__file__).resolve()), "--pc-worker"] if config == "pc-heuristic"
               else [sys.executable, "-m", "benchmarks.pace2018", "--worker"])
    command.append(str(directory / "request.json"))
    sampled_peak = 0
    reason = None
    start = time.monotonic()
    with (directory / "worker.log").open("w") as log:
        child = subprocess.Popen(command, cwd=directory, env=env, stdout=log, stderr=log,
                                 start_new_session=True)
        monitor = psutil.Process(child.pid)
        while child.poll() is None:
            try:
                rss = monitor.memory_info().rss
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
    progress = directory / "progress.json"
    row = json.loads(progress.read_text()) if progress.exists() else dict(case, phase="startup")
    if reason or child.returncode:
        row.update(status=reason or "worker_exit", feasible=False, returncode=child.returncode)
        for key in ("objective", "gap", "solution_edges", "solution_nodes", "reference_ratio",
                    "reference_optimal", "solver_proven_optimal"):
            row.pop(key, None)
    row.update(label=label, suite=suite, config=config, repeat=repeat, source_commit=commit,
               checkout=str(checkout), wall_seconds=elapsed,
               sampled_peak_rss_mb=sampled_peak / 1024**2,
               peak_rss_mb=max(row.get("peak_rss_mb", 0), sampled_peak / 1024**2),
               rss_measurement="max(worker ru_maxrss, 50ms sampled worker RSS)",
               rss_guard_gb=args.rss_gb, time_limit=args.time_limit,
               hard_address_space_limit=sys.platform == "linux" and config != "pc-heuristic",
               threads=1, seed=0)
    if row.get("feasible"):
        gap = row.get("gap")
        if gap is None or not math.isfinite(gap) or gap < 0:
            raise ValueError(f"Invalid gap in {name}: {gap}")
        if config == "heuristic":
            lower = row["objective"] - gap * max(1.0, abs(row["objective"]))
            if lower > row["reference_upper"] + 1e-6:
                raise ValueError(f"Reported lower bound contradicts reference in {name}")
            row["reported_lower_bound"] = lower
    write_json(result_path, row)
    print(json.dumps({k: row.get(k) for k in ("suite", "label", "repeat", "status", "objective",
                                             "gap", "wall_seconds", "peak_rss_mb")}), flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for label in ("main", "memory", "incumbent", "cuts", "pruning"):
        parser.add_argument(f"--{label}", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--pc-input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--time-limit", type=float, default=30)
    parser.add_argument("--rss-gb", type=float, default=4)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--suite", choices=("heuristic", "exact-control", "composition", "pc"), action="append")
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    packages = {p: metadata.version(p) for p in ("networkx", "numpy", "scipy", "highspy", "psutil")}
    write_json(args.output / "environment.json", dict(
        python=sys.version, executable=sys.executable, platform=platform.platform(),
        machine=platform.machine(), processor=platform.processor(), packages=packages,
        thread_environment=THREAD_ENV, driver_sha256=sha256(__file__),
        note="30s total wall cap; sampled RSS guard is not an address-space limit"))
    hard = pace_case(args.dataset, 3, "instance001.gr")
    composed = pace_case(args.dataset, 1, "instance101.gr")
    pc = dict(dataset="PCSPG-JMP", instance=args.pc_input.name, path=str(args.pc_input.resolve()),
              instance_sha256=sha256(args.pc_input), reference_lower=2808440.0, reference_upper=2808440.0,
              reference_source="Archived v1.1.0 Snellius Gurobi proof; not an official PACE instance")
    if pc["instance_sha256"] != "46eeff2f1905887dd1b81f9b7414a9369c1c106a4aa0571e61fdc49f949c224a":
        raise ValueError("PC input differs from archived proof input")
    suites = [("heuristic", "heuristic", hard, ["main", "memory", "incumbent"]),
              ("exact-control", "highs", hard, ["main", "incumbent"]),
              ("composition", "composition-highs", composed, ["main", "cuts"]),
              ("pc", "pc-heuristic", pc, ["main", "pruning"])]
    rows = []
    for suite, config, case, labels in suites:
        if args.suite and suite not in args.suite:
            continue
        for repeat in range(1, args.repeats + 1):
            order = labels if repeat % 2 else list(reversed(labels))
            for label in order:
                rows.append(supervise(getattr(args, label).resolve(), label, suite, config,
                                      repeat, case, args))
                write_json(args.output / "results.json", rows)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--pc-worker":
        pc_worker(sys.argv[2])
    else:
        main()
