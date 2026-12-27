"""One separate opt-in decomposition diagnostic, not part of the paired matrix."""
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import time

import supervisor

ROOT = Path(__file__).resolve().parent
BASELINE = Path('/private/tmp/steinerpy-postmerge-baseline')
INPUT = Path('/private/tmp/steinerpy-dp-inputs/Track1/instance068.gr')
OUTPUT = ROOT/'decomposition-probe'


def worker():
    import random
    random.seed(0)
    import networkx as nx
    import steinerpy.dreyfus_wagner as dw
    from steinerpy import SteinerProblem
    from benchmarks.stp_parser import read_stp
    from benchmarks.pace2018 import validate_solution
    case = next(c for c in json.loads((ROOT/'dp-default/selection.json').read_text())['cases']
                if c['id']=='track1-068')
    assert supervisor.sha256(INPUT)==case['sha256']
    row = dict(case, feasible=False, status='running', dp_calls=[], decompose=True)
    start = time.monotonic()
    graph, groups = read_stp(INPUT)
    problem = SteinerProblem(graph, groups, preprocess=True, dual_ascent=False)
    blocks = list(nx.biconnected_components(problem.graph))
    demands = problem._block_demanded_terminals(blocks, set(problem.terminal_groups[0]))
    row.update(reduced_nodes=len(problem.graph),reduced_edges=problem.graph.number_of_edges(),
               reduced_terminals=len(set(problem.terminal_groups[0])),fixed_cost=problem._fixed_cost(),
               blocks=[dict(nodes=len(blocks[i]),demanded_terminals=len(terms)) for i,terms in demands.items()])
    original_dp = dw.dreyfus_wagner

    def record(graph, terminals, *args, **kwargs):
        row['dp_calls'].append(dict(nodes=len(graph),edges=graph.number_of_edges(),terminals=len(set(terminals))))
        supervisor.write_json(OUTPUT/'worker.json',row)
        return original_dp(graph, terminals, *args, **kwargs)

    dw.dreyfus_wagner = record
    row['preprocess_seconds']=time.monotonic()-start
    supervisor.write_json(OUTPUT/'worker.json',row)
    solve = time.monotonic()
    solution = problem.get_solution(time_limit=25,threads=1,solver='highs',decompose=True)
    row['solve_seconds']=time.monotonic()-solve
    row.update(objective=solution.objective,gap=solution.gap,
               solution_edges=list(solution.original_selected_edges))
    row.update(validate_solution(graph,groups[0],row['solution_edges'],solution.objective,
                                 solution.gap,case['reference_lower'],case['reference_upper']))
    row.update(worker_seconds=time.monotonic()-start,
               peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2 if sys.platform=='darwin' else 1024))
    supervisor.write_json(OUTPUT/'worker.json',row)


def run():
    import psutil
    OUTPUT.mkdir(exist_ok=True)
    (OUTPUT/'worker.json').unlink(missing_ok=True)
    env=os.environ.copy()
    env.update(supervisor.THREAD_ENV,PYTHONPATH=str(BASELINE),STEINERPY_DW_MAX_TERMINALS='10')
    identity=dict(source_commit=subprocess.check_output(['git','-C',str(BASELINE),'rev-parse','HEAD'],text=True).strip(),
                  source_hashes={name:supervisor.sha256(BASELINE/'steinerpy'/name) for name in ('graph_reducer.py','objects.py','dreyfus_wagner.py')},
                  script_sha256=supervisor.sha256(__file__),input_sha256=supervisor.sha256(INPUT),
                  supervisor_sha256=supervisor.sha256(ROOT/'supervisor.py'),
                  selection_sha256=supervisor.sha256(ROOT/'dp-default/selection.json'),
                  environment={k:env[k] for k in supervisor.THREAD_ENV}|{'STEINERPY_DW_MAX_TERMINALS':'10'},
                  outer_wall_limit=30,rss_guard_gb=4,seed=0)
    supervisor.write_json(OUTPUT/'identity.json',identity)
    peak=0
    reason=None
    began=time.monotonic()
    with (OUTPUT/'worker.log').open('w') as stream:
        child=subprocess.Popen([sys.executable,__file__,'--worker'],cwd=OUTPUT,env=env,
                               stdout=stream,stderr=stream,start_new_session=True)
        process=psutil.Process(child.pid)
        while child.poll() is None:
            try: peak=max(peak,process.memory_info().rss)
            except psutil.NoSuchProcess: pass
            if time.monotonic()-began>=30: reason='timeout'
            if peak>4*1024**3: reason='sampled_rss_limit'
            if reason:
                try: os.killpg(child.pid,signal.SIGKILL)
                except ProcessLookupError: pass
                child.wait()
                break
            time.sleep(.05)
    path=OUTPUT/'worker.json'
    row=json.loads(path.read_text()) if path.exists() else dict(feasible=False)
    if reason or child.returncode:
        row.update(status=reason or 'worker_exit',returncode=child.returncode,feasible=False)
        for field in ('objective','gap','solution_edges','reference_optimal','solver_proven_optimal'):
            row.pop(field,None)
    row.update(wall_seconds=time.monotonic()-began,
               peak_rss_mb=max(row.get('peak_rss_mb',0),peak/1024**2),run_identity=identity)
    supervisor.write_json(OUTPUT/'result.json',row)
    print(json.dumps({key:value for key,value in row.items() if key!='solution_edges'}))


if __name__=='__main__':
    worker() if sys.argv[1:]==['--worker'] else run()
