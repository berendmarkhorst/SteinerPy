"""Matched classic PCSTP heuristic comparison; no solver source modifications."""
import argparse
import hashlib
import importlib.metadata as metadata
import json
import math
import os
from pathlib import Path
import platform
import resource
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
THREAD_ENV = dict.fromkeys(("STEINERPY_THREADS", "STEINERPY_REDUCE_JOBS",
    "STEINERPY_ASCENT_JOBS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"), "1")
THREAD_ENV.update(PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tree_hash(root):
    files = {str(p.relative_to(root)): sha(p) for p in sorted((root / "steinerpy").glob("*.py"))}
    files["benchmarks/stp_parser.py"] = sha(root / "benchmarks/stp_parser.py")
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def write(path, value):
    temp = Path(path).with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def pc_objective(graph, prizes, edges, nodes):
    selected = set(nodes)
    return sum(graph[u][v].get("weight", 1) for u, v in edges) + sum(
        p for v, p in prizes.items() if v not in selected)


def validate(graph, prizes, edges, nodes, objective, gap, upper):
    import networkx as nx
    if len(nodes) != len(set(nodes)) or not set(nodes) <= set(graph):
        raise ValueError("Invalid or duplicated selected vertex")
    tree = nx.Graph()
    tree.add_nodes_from(nodes)
    for u, v in edges:
        if u not in tree or v not in tree or not graph.has_edge(u, v) or tree.has_edge(u, v):
            raise ValueError("Invalid, duplicated, or unselected-endpoint original edge")
        tree.add_edge(u, v)
    if nodes and not nx.is_tree(tree):
        raise ValueError("Selected nodes are not a connected original tree")
    actual = pc_objective(graph, prizes, edges, nodes)
    if not math.isfinite(objective) or not math.isclose(objective, actual, rel_tol=1e-10, abs_tol=1e-6):
        raise ValueError("Original edge plus forgone-prize objective mismatch")
    if math.isnan(gap) or gap < 0:
        raise ValueError("Negative/NaN gap")
    lower = objective - gap * max(1.0, abs(objective)) if math.isfinite(gap) else None
    if lower is not None and (lower > upper + 1e-6 or lower > objective + 1e-6):
        raise ValueError("Reported lower bound contradicts a checked feasible upper bound")
    return actual, lower


def instrument(row, checkpoint):
    import steinerpy.pc_transform as pc
    import steinerpy.pc_reductions as reductions
    stats = dict(refine_entered=0, refine_completed=0, refine_seconds=0.0,
        refine_results=[], upper_bound_entered=0, upper_bound_completed=0,
        kernel_available=hasattr(pc, "_strong_prune_tree"), kernel_entered=0,
        kernel_completed=0, kernel_seconds=0.0, kernel_removal_calls=0,
        kernel_vertices_removed=0, kernel_max_input_vertices=0)
    row["instrumentation"] = stats
    original_refine = pc.refine_pcstp_tree

    def refine(graph, edges, nodes, prizes, weight="weight"):
        # Both versions receive the same observational wrapper; no candidate changes.
        stats["refine_entered"] += 1
        if stats["refine_entered"] == 1:
            checkpoint()
        before_nodes = set(nodes) | {v for e in edges for v in e}
        before = pc_objective(graph, prizes, edges, before_nodes)
        start = time.monotonic()
        result = original_refine(graph, edges, nodes, prizes, weight)
        elapsed = time.monotonic() - start
        stats["refine_completed"] += 1
        stats["refine_seconds"] += elapsed
        if result[2] > before + 1e-6:
            raise ValueError("Cleanup worsened its own input objective")
        stats["refine_results"].append(dict(phase=row["phase"], input_objective=before,
            output_objective=result[2], output_nodes=len(result[1]), seconds=elapsed))
        return result
    pc.refine_pcstp_tree = refine
    original_bound = reductions.pcstp_primal_upper_bound

    def upper_bound(*args, **kwargs):
        stats["upper_bound_entered"] += 1
        result = original_bound(*args, **kwargs)
        stats["upper_bound_completed"] += 1
        return result
    reductions.pcstp_primal_upper_bound = upper_bound
    if stats["kernel_available"]:
        original_kernel = pc._strong_prune_tree

        def kernel(tree, prizes, weight="weight"):
            stats["kernel_entered"] += 1
            if stats["kernel_entered"] == 1:
                checkpoint()
            start = time.monotonic()
            result = original_kernel(tree, prizes, weight)
            stats["kernel_seconds"] += time.monotonic() - start
            stats["kernel_completed"] += 1
            removed = len(tree) - len(result[1])
            stats["kernel_removal_calls"] += removed > 0
            stats["kernel_vertices_removed"] += removed
            stats["kernel_max_input_vertices"] = max(stats["kernel_max_input_vertices"], len(tree))
            return result
        pc._strong_prune_tree = kernel


def worker(path):
    request = json.loads(Path(path).read_text())
    row = dict(request["case"], status="running", phase="imports", feasible=False)
    checkpoint = lambda: write(request["progress"], row)
    began = time.monotonic()
    checkpoint()
    try:
        import logging
        import random
        logging.disable(logging.CRITICAL)
        random.seed(0)
        from benchmarks.stp_parser import read_pcspg
        from steinerpy import PrizeCollectingProblem
        graph, prizes = read_pcspg(request["input"])
        if any(not math.isfinite(d.get("weight", 1)) or d.get("weight", 1) < 0
               for _, _, d in graph.edges(data=True)) or any(not math.isfinite(p) or p < 0 for p in prizes.values()):
            raise ValueError("Classic PC validation requires nonnegative costs and prizes")
        row.update(parse_import_seconds=time.monotonic() - began, phase="construct")
        instrument(row, checkpoint)
        checkpoint()
        start = time.monotonic()
        problem = PrizeCollectingProblem(graph.copy(), [[max(prizes, key=prizes.get)]], prizes,
            penalty_cost=0, preprocess=False, pc_reduce=request["route"] == "pcd+trd" and "pcd+trd")
        row.update(constructor_seconds=time.monotonic() - start, phase="solve",
            ordinary_preprocess=problem.preprocess, reduction_stats=problem.pc_reduction_stats,
            reduced_nodes=len(problem.graph), reduced_edges=problem.graph.number_of_edges())
        checkpoint()
        start = time.monotonic()
        solution = problem.get_solution(exact=False, solver="highs", threads=1,
            time_limit=max(0, request["time_limit"] - (time.monotonic() - began) - 2))
        row["solve_seconds"] = time.monotonic() - start
        row["phase"] = "validate"
        checkpoint()
        edges, nodes = list(solution.original_selected_edges), list(solution.selected_nodes)
        objective, gap = float(solution.objective), float(solution.gap)
        _, lower = validate(graph, prizes, edges, nodes, objective, gap, row["historical_feasible_upper"])
        edge_cost = sum(graph[u][v].get("weight", 1) for u, v in edges)
        collected_prize = sum(prizes.get(v, 0) for v in nodes)
        if not math.isclose(solution.edge_cost, edge_cost, rel_tol=1e-10, abs_tol=1e-6) or not math.isclose(
                solution.total_prize, collected_prize, rel_tol=1e-10, abs_tol=1e-6):
            raise ValueError("Reported edge cost or collected prize differs from original certificate")
        reference = row["historical_reported_optimum"]
        row.update(status="proved_optimal" if gap == 0 else "feasible", phase="complete",
            feasible=True, objective=objective, gap=gap if math.isfinite(gap) else None,
            reported_lower_bound=lower, solver_proven_optimal=gap == 0,
            matches_historical_reported_optimum=reference is not None and abs(objective-reference) <= 1e-6,
            below_historical_reported_optimum=reference is not None and objective < reference-1e-6,
            historical_reference_gap=None if reference is None else (objective-reference)/max(1,abs(reference)),
            solution_edges=edges, solution_nodes=nodes, edge_cost=edge_cost, collected_prize=collected_prize,
            forgone_prize=sum(prizes.values())-collected_prize, solver_reported_seconds=solution.runtime)
    except Exception as error:
        row.update(status="error", error=f"{type(error).__name__}: {error}")
    row.update(worker_seconds=time.monotonic()-began,
        final_ru_maxrss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2 if sys.platform == "darwin" else 1024))
    checkpoint()


def supervise(label, route, repeat, case, args, identity):
    import psutil
    directory = args.output / f"{route}-{case['instance']}-{label}-r{repeat}"
    directory.mkdir(parents=True, exist_ok=True)
    final = directory / "result.json"
    if final.exists():
        previous = json.loads(final.read_text())
        if previous["run_identity"] != identity:
            raise ValueError("Resume identity mismatch")
        return previous
    request = dict(case=case, input=str(args.dataset / case["instance"]), route=route,
        time_limit=30, progress=str(directory / "progress.json"))
    write(directory / "request.json", request)
    env = os.environ.copy()
    env.update(THREAD_ENV, PYTHONPATH=str(getattr(args, label)))
    peak = 0
    reason = None
    began = time.monotonic()
    with (directory / "worker.log").open("w") as log:
        child = subprocess.Popen([sys.executable, str(HERE / "measure.py"), "--worker", str(directory / "request.json")],
            cwd=directory, env=env, stdout=log, stderr=log, start_new_session=True)
        monitor = psutil.Process(child.pid)
        while child.poll() is None:
            try:
                peak = max(peak, monitor.memory_info().rss)
            except psutil.NoSuchProcess:
                pass
            if peak > 4*1024**3: reason = "sampled_rss_limit"
            elif time.monotonic()-began >= 30: reason = "timeout"
            if reason:
                try: os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError: pass
                child.wait()
                break
            time.sleep(0.05)
    row = json.loads(Path(request["progress"]).read_text()) if Path(request["progress"]).exists() else dict(case,phase="startup")
    if reason or child.returncode:
        row.update(status=reason or "worker_exit", feasible=False, returncode=child.returncode)
        for k in ("objective","gap","reported_lower_bound","solver_proven_optimal","solution_edges","solution_nodes",
                  "matches_historical_reported_optimum","below_historical_reported_optimum","historical_reference_gap",
                  "edge_cost","collected_prize","forgone_prize"):
            row.pop(k,None)
    row.update(label=label, route=route, repeat=repeat, run_identity=identity,
        wall_seconds=time.monotonic()-began, sampled_peak_rss_mb=peak/1024**2,
        peak_rss_mb=max(peak/1024**2,row.get("final_ru_maxrss_mb",0)),
        rss_measurement="max(final ru_maxrss, 50ms sampled direct worker RSS)",
        sampled_rss_guard_gib=4, hard_address_space_limit=False, whole_worker_wall_seconds=30)
    write(final,row)
    print(json.dumps({k:row.get(k) for k in ("instance","label","route","repeat","status","objective","wall_seconds","peak_rss_mb")}),flush=True)
    return row


def self_check():
    import networkx as nx
    g=nx.Graph();g.add_edge(1,2,weight=2);g.add_node(3);p={1:5,2:1,3:1}
    assert validate(g,p,[],[],7,float("inf"),3)==(7,None)
    assert validate(g,p,[],[1],2,0,2)==(2,2)
    assert validate(g,p,[(1,2)],[1,2],3,1/3,2)==(3,2)
    for edges,nodes,obj,gap in [([], [1,3],1,0), ([(1,3)],[1,3],1,0), ([],[1,1],2,0),
        ([(1,2),(2,1)],[1,2],5,0), ([],[1],99,0), ([],[1],2,-1), ([],[1],2,float("nan"))]:
        try:validate(g,p,edges,nodes,obj,gap,2)
        except ValueError:pass
        else:raise AssertionError("Invalid certificate accepted")
    print("PC empty/singleton/tree/objective/gap self-checks passed")


def check_references(args, selection):
    import runpy
    read_pcspg = runpy.run_path(str(args.baseline / "benchmarks/stp_parser.py"))["read_pcspg"]
    references = json.loads((HERE / "historical-references.json").read_text())
    by_name = {r["instance"]: r for r in references}
    if len(by_name) != len(references) or set(by_name) != {c["instance"] for c in selection["cases"]}:
        raise ValueError("Historical certificate manifest differs from selected cases")
    for case in selection["cases"]:
        reference = by_name[case["instance"]]
        if reference["input_sha256"] != case["sha256"]:
            raise ValueError("Historical reference input checksum mismatch")
        graph, prizes = read_pcspg(str(args.dataset / case["instance"]))
        validate(graph, prizes, reference["solution_edges"], reference["solution_nodes"],
                 reference["objective"], float("inf"), case["historical_feasible_upper"])
        if reference["objective"] != case["historical_feasible_upper"] or (
            reference["objective"] if reference["solver_proven_optimal"] else None
        ) != case["historical_reported_optimum"]:
            raise ValueError("Historical bound metadata differs from checked certificate")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker",type=Path);parser.add_argument("--self-check",action="store_true")
    for key in ("baseline","pruning","dataset","output"):parser.add_argument("--"+key,type=Path)
    args=parser.parse_args()
    if args.worker:return worker(args.worker)
    if args.self_check:return self_check()
    if any(getattr(args,key) is None for key in ("baseline","pruning","dataset","output")):parser.error("checkout, dataset and output paths required")
    args.output.mkdir(parents=True,exist_ok=True)
    selection=json.loads((HERE/"selection.json").read_text())
    for label in ("baseline","pruning"):
        if tree_hash(getattr(args,label)) != selection["source_revisions"][label]["tree_sha256"]:raise ValueError("Measured source tree differs from pinned revision")
    for case in selection["cases"]:
        if sha(args.dataset/case["instance"]) != case["sha256"]:raise ValueError("Input checksum mismatch")
    check_references(args, selection)
    environment=dict(python=sys.version,platform=platform.platform(),machine=platform.machine(),
        packages={p:metadata.version(p) for p in ("networkx","numpy","scipy","highspy","psutil")},
        thread_environment=THREAD_ENV,driver_sha256=sha(HERE/"measure.py"),selection_sha256=sha(HERE/"selection.json"),
        historical_references_sha256=sha(HERE/"historical-references.json"))
    write(args.output/"environment.json",environment)
    rows=[]
    for route in ("heuristic","pcd+trd"):
        for case in selection["cases"]:
            if route=="pcd+trd" and case["instance"] not in selection["reduction_cases"]:continue
            for repeat in (1,2):
                for label in (["baseline","pruning"] if repeat==1 else ["pruning","baseline"]):
                    while (args.output/"PAUSE").exists():time.sleep(1)
                    identity=dict(environment,source=selection["source_revisions"][label],route=route,
                        input_sha256=case["sha256"],time_limit=30,rss_guard_gib=4)
                    rows.append(supervise(label,route,repeat,case,args,identity));write(args.output/"results.json",rows)


if __name__=="__main__":main()
