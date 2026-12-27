"""One fresh SCIP-Jack process with an independently checked original tree.

Run with ``python scip_worker.py request.json`` under the sweep's wall/RSS
supervisor. Only the standard library is loaded before the native solver exits.
The native process inherits the worker's process group for supervisor cleanup.
"""

import hashlib
import json
import math
from pathlib import Path
import re
import resource
import subprocess
import sys
import time


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def parse_finalsolution(text):
    """Accept one complete original-graph DIMACS solution section."""
    sections = []
    current = None
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0].lower() == "section":
            if current is not None:
                raise ValueError("unterminated final solution section")
            if parts[1:] == ["Finalsolution"]:
                current = []
        elif current is not None:
            if parts[0].lower() == "end":
                sections.append(current)
                current = None
            else:
                current.append(parts)
    if current is not None or len(sections) != 1:
        raise ValueError("expected one complete final solution section")
    vertices, edges = [], []
    counts = {}
    for parts in sections[0]:
        if parts[0] in ("Vertices", "Edges") and len(parts) == 2:
            if parts[0] in counts:
                raise ValueError("duplicate solution count")
            counts[parts[0]] = int(parts[1])
        elif parts[0] == "V" and len(parts) == 2:
            vertices.append(int(parts[1]))
        elif parts[0] == "E" and len(parts) == 3:
            edges.append([int(parts[1]), int(parts[2])])
        else:
            raise ValueError("unexpected final solution record")
    if counts != {"Vertices": len(vertices), "Edges": len(edges)}:
        raise ValueError("solution counts do not match records")
    if len(set(vertices)) != len(vertices):
        raise ValueError("duplicate solution vertex")
    if any(v < 1 for v in vertices) or any(v < 1 for edge in edges for v in edge):
        raise ValueError("invalid one-based solution vertex")
    if not {v for edge in edges for v in edge}.issubset(vertices):
        raise ValueError("edge endpoint missing from solution vertices")
    return vertices, edges


def parse_stdout(text):
    def last(pattern):
        values = re.findall(pattern, text, re.MULTILINE)
        return values[-1].strip() if values else None

    def finite_bound(label):
        token = last(r"^\s*" + label + r"\s*:\s*(\S+)")
        try:
            value = float(token)
        except (TypeError, ValueError):
            return None
        # SCIP uses a large finite sentinel for infinity.
        return value if math.isfinite(value) and abs(value) < 1e19 else None

    return {
        "scip_status": last(r"^\s*SCIP Status\s*:\s*(.+)$"),
        "scip_primal_bound": finite_bound("Primal Bound"),
        "scip_dual_bound": finite_bound("Dual Bound"),
        "scip_reported_gap_percent": finite_bound("Gap"),
        "scip_version_line": last(r"^(SCIP version .+)$"),
    }


def run_scip(request_path):
    request_path = Path(request_path).resolve()
    request = json.loads(request_path.read_text())
    progress = Path(request["progress"])
    directory = request_path.parent
    settings = directory / "scip-settings.set"
    stdout_path = directory / "scip.stdout.log"
    solution_path = directory / "scip-solution.stplog"
    row = dict(request["case"])
    row.update(status="running", phase="native_setup", feasible=False,
               solver_proven_optimal=False, reference_optimal=False)
    started = time.monotonic()
    process = None
    unit = 1024**2 if sys.platform == "darwin" else 1024
    write_json(progress, row)
    try:
        instance = Path(row["path"]).resolve()
        if hashlib.sha256(instance.read_bytes()).hexdigest() != row["instance_sha256"]:
            raise ValueError("instance hash differs from manifest")
        binary = Path(request["scip_binary"]).resolve()
        row["scip_binary_sha256"] = hashlib.sha256(binary.read_bytes()).hexdigest()
        if any(c in str(solution_path) for c in ('"', '\n', '\r')):
            raise ValueError("unsupported log path characters")
        solution_path.unlink(missing_ok=True)
        native_limit = max(0, float(request["time_limit"]) -
                           (time.monotonic() - started) - 2)
        setting_text = (
            f"limits/time = {native_limit:.9f}\n"
            "timing/clocktype = 2\n"
            "timing/reading = FALSE\n"
            "lp/threads = 1\n"
            "parallel/maxnthreads = 1\n"
            "randomization/randomseedshift = 0\n"
            "randomization/permutationseed = 0\n"
            "stp/countpresoltime = TRUE\n"
            f'stp/logfile = "{solution_path}"\n'
        )
        settings.write_text(setting_text)
        row.update(native_time_limit=native_limit,
                   native_logs=[settings.name, stdout_path.name, solution_path.name],
                   phase="native_solve")
        native_started = time.monotonic()
        with stdout_path.open("w") as stream:
            process = subprocess.Popen(
                [str(binary), "-f", str(instance), "-s", str(settings)],
                cwd=directory, stdout=stream, stderr=subprocess.STDOUT,
            )
            row["native_pid"] = process.pid
            write_json(progress, row)
            row["native_returncode"] = process.wait()
        row.update(native_elapsed_seconds=time.monotonic() - native_started,
                   native_peak_rss_mb=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / unit,
                   native_finished=True, phase="validate")
        row.pop("native_pid", None)
        row.update(parse_stdout(stdout_path.read_text(errors="replace")))
        write_json(progress, row)
        if row["native_returncode"] != 0:
            raise ValueError(f'native exit code {row["native_returncode"]}')
        if not solution_path.is_file() or row["scip_primal_bound"] is None:
            row.update(status="no_incumbent", phase="complete")
        else:
            vertices, edges = parse_finalsolution(solution_path.read_text())
            row["solution_edges"] = edges
            primal, dual = row["scip_primal_bound"], row["scip_dual_bound"]
            if primal is None:
                raise ValueError("no finite native primal bound")
            if dual is not None and dual > primal + 1e-6:
                raise ValueError("native dual bound exceeds primal bound")
            if dual is not None and dual > row["reference_upper"] + 1e-6:
                raise ValueError("native dual bound exceeds published feasible bound")
            optimal_status = "[optimal solution found]" in (row["scip_status"] or "")
            closed_bounds = dual is not None and math.isclose(primal, dual, rel_tol=0, abs_tol=1e-6)
            if optimal_status and not closed_bounds:
                raise ValueError("native optimal status without matching finite bounds")
            proven = optimal_status and closed_bounds
            bound_gap = ((primal - dual) / max(abs(primal), 1)
                         if dual is not None else None)
            gap = 0.0 if proven else (bound_gap if bound_gap and bound_gap > 0 else None)
            # Import Python graph packages only after the native process exits.
            from benchmarks.stp_parser import read_stp
            from benchmarks.pace2018 import validate_solution

            graph, groups = read_stp(str(instance))
            if not set(groups[0]).issubset(vertices) or not set(vertices).issubset(graph.nodes):
                raise ValueError("invalid solution vertex set")
            if set(vertices) != set(groups[0]) | {v for edge in edges for v in edge}:
                raise ValueError("solution includes isolated nonterminal vertices")
            row.update(nodes=len(graph), edges=graph.number_of_edges(), terminals=len(groups[0]),
                       objective=primal, gap=gap, bound_gap=bound_gap)
            row.update(validate_solution(graph, groups[0], edges, primal, gap,
                                         row["reference_lower"], row["reference_upper"]))
            row.update(solver_proven_optimal=proven,
                       status="optimal" if proven else "feasible", phase="complete")
    except Exception as error:
        row.update(status="error", feasible=False, solver_proven_optimal=False,
                   error=f"{type(error).__name__}: {error}")
    finally:
        if process is not None and process.poll() is None:
            process.kill()
            process.wait()
        row.update(worker_seconds=time.monotonic() - started,
                   validation_worker_peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / unit)
        write_json(progress, row)
    return row


if __name__ == "__main__":
    run_scip(sys.argv[1])
