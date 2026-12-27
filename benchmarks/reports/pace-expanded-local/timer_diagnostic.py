"""Supplementary HiGHS timer diagnosis, excluded from the frozen sweep.

Run only after the timed sweep, with PYTHONPATH pointing at selected-node-cuts:
python timer_diagnostic.py PATH/Track1/instance101.gr output.json

The original branch's probe and LP method execute unchanged. A fresh HiGHS
instance then solves a copy of the exact same strengthened model as an LP.
The diagnostic stops before the branch's second MIP solve; no solver source,
frozen driver, or benchmark observation is changed.
"""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


class DiagnosticComplete(Exception):
    pass


def main(instance, output):
    # Match the sweep's thread settings before importing native libraries.
    for key in ("STEINERPY_THREADS", "STEINERPY_REDUCE_JOBS", "STEINERPY_ASCENT_JOBS",
                "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[key] = "1"
    import highspy as hp
    import steinerpy
    from benchmarks.pace2018 import composition_problem
    from benchmarks.stp_parser import read_stp
    from steinerpy._selection_model import SelectionModel

    source = Path(steinerpy.__file__).resolve().parent / "_selection_model.py"
    row = {
        "purpose": "supplementary timer diagnosis; not a frozen sweep observation",
        "highs_version": hp.Highs().version(),
        "source_commit": subprocess.check_output(
            ["git", "-C", str(source.parent), "rev-parse", "HEAD"], text=True).strip(),
        "selection_model_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "instance": instance.name,
        "instance_sha256": hashlib.sha256(instance.read_bytes()).hexdigest(),
        "probe": [],
    }
    original_optimize = SelectionModel._optimize
    original_relaxation = SelectionModel._relaxation_values

    def optimize(self, objective, deadline):
        record = {"runtime_before": self.model.getRunTime(),
                  "requested_remaining": deadline - time.perf_counter()}
        start = time.perf_counter()
        result = original_optimize(self, objective, deadline)
        record.update(wall_seconds=time.perf_counter() - start,
                      runtime_after=self.model.getRunTime(),
                      model_status=str(self.model.getModelStatus()),
                      configured_time_limit=self.model.getOptionValue("time_limit")[1])
        row["probe"].append(record)
        return result

    def relaxation(self, objective, deadline):
        before = self.model.getRunTime()
        requested = deadline - time.perf_counter()
        start = time.perf_counter()
        values = original_relaxation(self, objective, deadline)
        row["original_lp"] = {
            "runtime_before": before,
            "requested_remaining": requested,
            "configured_time_limit": self.model.getOptionValue("time_limit")[1],
            "runtime_after": self.model.getRunTime(),
            "wall_seconds": time.perf_counter() - start,
            "model_status": str(self.model.getModelStatus()),
            "returned_values": values is not None,
            "columns": self.model.getNumCol(),
            "rows": self.model.getNumRow(),
            "simplex_iterations": self.model.getInfo().simplex_iteration_count,
        }
        fresh = hp.Highs()
        fresh.setOptionValue("output_flag", False)
        fresh.setOptionValue("threads", 1)
        copied = fresh.passModel(self.model.getModel())
        if copied != hp.HighsStatus.kOk:
            raise RuntimeError(f"control model copy failed: {copied}")
        fresh.setOptionValue("solve_relaxation", True)
        fresh.setOptionValue("time_limit", 1.0)
        row["fresh_lp"] = {
            "runtime_before": fresh.getRunTime(),
            "configured_time_limit": 1.0,
            "columns": fresh.getNumCol(),
            "rows": fresh.getNumRow(),
            "control": "new Highs instance, exact current model copy, same objective, LP relaxation",
        }
        start = time.perf_counter()
        status = fresh.run()
        row["fresh_lp"].update(
            api_status=str(status), wall_seconds=time.perf_counter() - start,
            runtime_after=fresh.getRunTime(), model_status=str(fresh.getModelStatus()),
            simplex_iterations=fresh.getInfo().simplex_iteration_count,
            objective=(fresh.getObjectiveValue()
                       if fresh.getModelStatus() == hp.HighsModelStatus.kOptimal else None),
        )
        raise DiagnosticComplete()

    SelectionModel._optimize = optimize
    SelectionModel._relaxation_values = relaxation
    started = time.perf_counter()
    try:
        graph, groups = read_stp(str(instance))
        composition_problem(graph, groups).get_solution(time_limit=30, solver="highs", threads=1)
        row["diagnostic_status"] = "separator_not_reached"
    except DiagnosticComplete:
        row["diagnostic_status"] = "complete"
    finally:
        SelectionModel._optimize = original_optimize
        SelectionModel._relaxation_values = original_relaxation
        row["wall_seconds"] = time.perf_counter() - started
        output.write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
    return row


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
