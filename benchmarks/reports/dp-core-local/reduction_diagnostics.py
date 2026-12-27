"""Constructor-only checks of existing reduction options on the motivating core."""
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

import supervisor

ROOT=Path(__file__).resolve().parent
BASE=Path('/private/tmp/steinerpy-postmerge-baseline')
INPUT=Path('/private/tmp/steinerpy-pace-inputs/Track3/instance001.gr')


def worker(mode):
    import logging
    logging.disable(logging.CRITICAL)
    import steinerpy.graph_reducer as reducer
    from steinerpy import SteinerProblem
    from benchmarks.stp_parser import read_stp
    stats={}
    for name in ('_sl_pass','_nv_pass','long_edge_deletions'):
        original=getattr(reducer,name)
        stats[name]=dict(calls=0,nonempty_results=0)
        def wrap(*args,_name=name,_original=original,**kwargs):
            value=_original(*args,**kwargs)
            stats[_name]['calls']+=1
            stats[_name]['nonempty_results']+=bool(value)
            return value
        setattr(reducer,name,wrap)
    if mode=='extended_rounds':
        reducer._HEAVY_MIN_PROGRESS=0
        reducer._HEAVY_MAX_ROUNDS=100
    graph,groups=read_stp(INPUT)
    start=time.monotonic()
    problem=SteinerProblem(graph,groups,preprocess=True,dual_ascent=False,da_reduce=(mode=='dual_ascent_reduction'))
    elapsed=time.monotonic()-start
    canonical=sorted((min(u,v),max(u,v),data.get('weight',1)) for u,v,data in problem.graph.edges(data=True))
    print(json.dumps(dict(mode=mode,preprocess_seconds=elapsed,original_terminals=len(groups[0]),
        reduced_nodes=len(problem.graph),reduced_edges=problem.graph.number_of_edges(),
        reduced_terminals=sorted(set(problem.terminal_groups[0])),fixed_cost=problem._fixed_cost(),
        canonical_graph_sha256=hashlib.sha256(json.dumps(canonical).encode()).hexdigest(),
        pass_counts=stats,peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2 if sys.platform=='darwin' else 1024))))


def run():
    rows=[]
    env=os.environ.copy()
    env.update(supervisor.THREAD_ENV,PYTHONPATH=str(BASE),STEINERPY_DW_MAX_TERMINALS='10')
    identity=dict(source_commit=subprocess.check_output(['git','-C',str(BASE),'rev-parse','HEAD'],text=True).strip(),
        source_hashes={name:supervisor.sha256(BASE/'steinerpy'/name) for name in ('objects.py','graph_reducer.py','dual_ascent.py')},
        input_sha256=supervisor.sha256(INPUT),script_sha256=supervisor.sha256(__file__),
        supervisor_sha256=supervisor.sha256(ROOT/'supervisor.py'),per_process_timeout_seconds=30,
        environment={k:env[k] for k in supervisor.THREAD_ENV}|{'STEINERPY_DW_MAX_TERMINALS':'10'})
    for mode in ('default','extended_rounds','dual_ascent_reduction'):
        result=subprocess.run([sys.executable,__file__,'--worker',mode],env=env,cwd=BASE,
            capture_output=True,text=True,timeout=30,check=True)
        rows.append(json.loads(result.stdout))
    supervisor.write_json(ROOT/'reduction-diagnostics.json',dict(run_identity=identity,observations=rows))
    print(json.dumps(rows,indent=2))


if __name__=='__main__':
    worker(sys.argv[2]) if sys.argv[1:2]==['--worker'] else run()
