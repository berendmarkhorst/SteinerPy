"""Bounded matched reduction study; use only after candidate/CPU review clearance."""
import argparse
import csv
import hashlib
import importlib.metadata as metadata
import json
import math
import os
from pathlib import Path
import platform
import random
import resource
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
THREAD_ENV = dict.fromkeys(('STEINERPY_THREADS', 'STEINERPY_REDUCE_JOBS',
    'STEINERPY_ASCENT_JOBS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
    'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'), '1')
THREAD_ENV.update(PYTHONDONTWRITEBYTECODE='1', PYTHONHASHSEED='0')
SCORED = ('objective', 'gap', 'reported_lower_bound', 'solution_edges', 'solution_nodes',
    'reference_ratio', 'reference_optimal', 'solver_proven_optimal')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path = Path(path)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def validate(graph, terminals, edges, objective, gap, lower, upper):
    import networkx as nx
    tree = nx.Graph()
    tree.add_nodes_from(terminals)
    for u, v in edges:
        if not graph.has_edge(u, v) or tree.has_edge(u, v):
            raise ValueError('Invalid or duplicated original edge')
        cost = graph[u][v].get('weight', 1)
        if not math.isfinite(cost) or cost < 0:
            raise ValueError('Original edge cost must be finite and nonnegative')
        tree.add_edge(u, v, weight=cost)
    if not nx.is_tree(tree):
        raise ValueError('Returned original edges do not form a terminal-spanning tree')
    actual = sum(d['weight'] for _, _, d in tree.edges(data=True))
    if not math.isfinite(objective) or not math.isclose(objective, actual, rel_tol=1e-9, abs_tol=1e-6):
        raise ValueError('Original edge objective mismatch')
    if objective < lower - 1e-6 or math.isnan(gap) or gap < 0:
        raise ValueError('Objective/reference or gap inconsistency')
    bound = objective - gap * max(1.0, abs(objective)) if math.isfinite(gap) else None
    if bound is not None and (bound > upper + 1e-6 or bound > objective + 1e-6):
        raise ValueError('Reported bound contradicts a checked feasible upper')
    return dict(feasible=True, status='proved_optimal' if gap == 0 else 'feasible',
        solution_nodes=list(tree), reported_lower_bound=bound, solver_proven_optimal=gap == 0,
        reference_optimal=lower == upper and abs(objective-upper) <= 1e-6,
        reference_ratio=upper/objective if objective else 1.0)


def install_instrumentation(directory, symbol, kind):
    import steinerpy.dreyfus_wagner as dw
    import steinerpy.graph_reducer as reducer
    from steinerpy import SteinerProblem
    stats = dict(dp_environment=os.environ['STEINERPY_DW_MAX_TERMINALS'],
        effective_terminal_limit=dw.dw_max_terminals(), constructor_entered=0,
        constructor_completed=0, dp_entered=0, dp_completed=0,
        rule_symbol=symbol, rule_result_kind=kind, rule_available=bool(symbol and hasattr(reducer, symbol)),
        rule_entered=0, rule_completed=0, rule_seconds=0.0, rule_calls=[])
    save = lambda: write(directory/'instrumentation.json', stats)
    save()
    init = SteinerProblem.__init__

    def initialize(self, *args, **kwargs):
        stats['constructor_entered'] += 1
        save()
        began = time.monotonic()
        init(self, *args, **kwargs)
        stats.update(constructor_completed=stats['constructor_completed']+1,
            constructor_seconds=time.monotonic()-began, reduced_nodes=len(self.graph),
            reduced_edges=self.graph.number_of_edges(),
            reduced_terminals=len(set(self.terminal_groups[0])), fixed_cost=self._fixed_cost(),
            dp_eligible=self._dw_eligible(),
            reduced_graph_sha256=hashlib.sha256(json.dumps(sorted(
                (min(u,v),max(u,v),d.get(self.weight,1)) for u,v,d in self.graph.edges(data=True))).encode()).hexdigest())
        save()
    SteinerProblem.__init__ = initialize
    original_dp = dw.dreyfus_wagner

    def dp(*args, **kwargs):
        stats['dp_entered'] += 1
        save()
        result = original_dp(*args, **kwargs)
        stats['dp_completed'] += 1
        save()
        return result
    dw.dreyfus_wagner = dp
    if stats['rule_available']:
        original_rule = getattr(reducer, symbol)

        def rule(graph, *args, **kwargs):
            stats['rule_entered'] += 1
            save()
            before = len(graph), graph.number_of_edges()
            began = time.monotonic()
            result = original_rule(graph, *args, **kwargs)
            elapsed = time.monotonic()-began
            stats['rule_completed'] += 1
            stats['rule_seconds'] += elapsed
            call=dict(before_nodes=before[0],before_edges=before[1],
                after_nodes=len(graph),after_edges=graph.number_of_edges(),seconds=elapsed)
            if kind=='node-edge-certificates':
                call.update(returned_node_certificates=len(result[0]),returned_edge_certificates=len(result[1]))
            else:
                call['returned_seed_count']=len(result)
            stats['rule_calls'].append(call)
            save()
            return result
        setattr(reducer, symbol, rule)
    return stats


def worker(path):
    request = json.loads(Path(path).read_text())
    progress = Path(request['progress'])
    began = time.monotonic()
    random.seed(0)
    write(progress, dict(request['case'],status='running',phase='imports',feasible=False))
    import steinerpy
    if not Path(steinerpy.__file__).resolve().is_relative_to(Path(request['checkout']).resolve()/'steinerpy'):
        raise RuntimeError('Imported source is outside the requested checkout')
    stats = install_instrumentation(progress.parent,request['rule_symbol'],request['rule_result_kind'])
    if request['stage'] == 'constructor':
        from benchmarks.stp_parser import read_stp
        from steinerpy import SteinerProblem
        row = dict(request['case'],status='running',phase='parse',feasible=False)
        write(progress,row)
        try:
            graph,groups = read_stp(request['case']['path'])
            row['phase']='preprocess';write(progress,row)
            SteinerProblem(graph,groups,preprocess=True,dual_ascent=False)
            row.update(status='constructed',phase='complete',**{k:stats[k] for k in (
                'reduced_nodes','reduced_edges','reduced_terminals','fixed_cost','constructor_seconds')})
        except Exception as error:
            row.update(status='error',error=f'{type(error).__name__}: {error}')
        row.update(worker_seconds=time.monotonic()-began,
            peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2 if sys.platform=='darwin' else 1024))
        write(progress,row)
    else:
        from benchmarks import pace2018
        pace2018.validate_solution = validate
        pace2018.worker(path)


def source_identity(checkout):
    files = {str(p.relative_to(checkout)):sha(p) for p in sorted((checkout/'steinerpy').rglob('*.py'))}
    for name in ('benchmarks/pace2018.py','benchmarks/stp_parser.py'):
        files[name]=sha(checkout/name)
    commit=subprocess.check_output(['git','-C',str(checkout),'rev-parse','HEAD'],text=True).strip()
    dirty=subprocess.check_output(['git','-C',str(checkout),'status','--porcelain','--untracked-files=all','--','steinerpy','benchmarks/pace2018.py','benchmarks/stp_parser.py'])
    if dirty:raise ValueError('Measured solver/parser sources must be committed before execution')
    return dict(commit=commit,files_sha256=files,tree_sha256=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest())


def supervise(args,case,label,repeat,identity):
    import psutil
    directory=args.output/f"{args.stage}-{case['id']}-{label}-r{repeat}"
    directory.mkdir(parents=True,exist_ok=True)
    final=directory/'result.json'
    if final.exists():
        row=json.loads(final.read_text())
        if row['run_identity'] != identity:raise ValueError('Resume identity mismatch')
        return row
    checkout=getattr(args,label).resolve()
    request=dict(case=case,checkout=str(checkout),stage=args.stage,rule_symbol=args.rule_symbol,rule_result_kind=args.rule_result_kind,
        config='highs',time_limit=30,memory_gb=4,progress=str(directory/'progress.json'))
    write(directory/'request.json',request)
    env={k:v for k,v in os.environ.items() if not k.startswith('STEINERPY_')}
    env.update(identity['thread_environment'],PYTHONPATH=str(checkout))
    began=time.monotonic();peak=0;reason=None
    with (directory/'worker.log').open('w') as log:
        child=subprocess.Popen([sys.executable,str(HERE/'measure.py'),'--worker',str(directory/'request.json')],
            env=env,cwd=directory,stdout=log,stderr=log,start_new_session=True)
        monitor=psutil.Process(child.pid)
        while child.poll() is None:
            try:peak=max(peak,monitor.memory_info().rss)
            except psutil.NoSuchProcess:pass
            if peak>4*1024**3:reason='sampled_rss_limit'
            elif time.monotonic()-began>=30:reason='timeout'
            if reason:
                try:os.killpg(child.pid,signal.SIGKILL)
                except ProcessLookupError:pass
                child.wait();break
            time.sleep(.05)
    row=json.loads(Path(request['progress']).read_text()) if Path(request['progress']).exists() else dict(case,phase='startup',feasible=False)
    row['raw_worker_status']=row.get('status')
    if reason or child.returncode:
        row.update(status=reason or 'worker_exit',feasible=False,returncode=child.returncode)
    elif row.get('error')=='RuntimeError: Exact solve stopped before finding a connectivity-valid feasible incumbent.':
        row['status']='no_incumbent'
    elif row.get('status')=='error' and row.get('phase')=='validate':
        row['status']='invalid_certificate'
    if not row.get('feasible'):
        for k in SCORED:row.pop(k,None)
    if (directory/'instrumentation.json').exists():
        row['instrumentation']=json.loads((directory/'instrumentation.json').read_text())
    row.update(label=label,stage=args.stage,repeat=repeat,run_identity=identity,
        wall_seconds=time.monotonic()-began,sampled_peak_rss_mb=peak/1024**2,
        peak_rss_mb=max(peak/1024**2,row.get('peak_rss_mb',0)),
        rss_measurement='max(final ru_maxrss, 50ms sampled direct worker RSS)',
        whole_worker_wall_seconds=30,sampled_rss_guard_gib=4,
        hard_address_space_limit=sys.platform=='linux' and args.stage!='constructor')
    write(final,row)
    print(json.dumps({k:row.get(k) for k in ('id','label','stage','repeat','status','objective','wall_seconds','peak_rss_mb')}),flush=True)
    return row


def self_check():
    import networkx as nx
    g=nx.Graph();g.add_weighted_edges_from([(1,2,2),(2,3,3),(1,3,9)])
    a=validate(g,[1,3],[(1,2),(2,3)],5,float('inf'),5,5)
    assert a['reference_optimal'] and not a['solver_proven_optimal'] and a['reported_lower_bound'] is None
    assert validate(g,[1,3],[(1,2),(2,3)],5,0,5,5)['solver_proven_optimal']
    for edges,obj,gap in [([(1,2)],2,0),([(1,2),(2,1)],4,0),([(1,4)],1,0),([(1,2),(2,3),(1,3)],14,0),([(1,2),(2,3)],4,0),([(1,2),(2,3)],5,-1)]:
        try:validate(g,[1,3],edges,obj,gap,5,5)
        except ValueError:pass
        else:raise AssertionError('Invalid original certificate accepted')
    print('Original-edge tree/objective/gap/proof self-checks passed')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker',type=Path);parser.add_argument('--self-check',action='store_true')
    for key in ('baseline','candidate','output'):parser.add_argument('--'+key,type=Path)
    parser.add_argument('--input-map',type=Path,default=HERE/'local-inputs.json')
    parser.add_argument('--selection',type=Path,default=HERE/'selection.json')
    parser.add_argument('--rule-result-kind',choices=('mutating-pass','node-edge-certificates'),default='mutating-pass')
    parser.add_argument('--reference-dir',type=Path)
    parser.add_argument('--stage',choices=('constructor','exact','dp11'),default='constructor')
    parser.add_argument('--case',action='append');parser.add_argument('--rule-symbol',default='')
    args=parser.parse_args()
    if args.worker:return worker(args.worker)
    if args.self_check:return self_check()
    if any(getattr(args,k) is None for k in ('baseline','candidate','output','reference_dir')):parser.error('Both checkouts, reference directory and output are required')
    selection=json.loads(args.selection.read_text())
    local=json.loads(args.input_map.read_text());args.output=args.output.resolve();args.output.mkdir(parents=True,exist_ok=True)
    sources={label:source_identity(getattr(args,label).resolve()) for label in ('baseline','candidate')}
    if sources['baseline']['commit'] != selection['primary']['source_baseline_commit']:raise ValueError('Baseline is not the predeclared isolated main commit')
    expected_candidate=selection['primary'].get('source_candidate_commit')
    if expected_candidate and sources['candidate']['commit'] != expected_candidate:raise ValueError('Candidate differs from the frozen source commit')
    subprocess.run(['git','-C',str(args.candidate),'merge-base','--is-ancestor',sources['baseline']['commit'],sources['candidate']['commit']],check=True)
    candidate_patch=subprocess.check_output(['git','-C',str(args.candidate),'diff',sources['baseline']['commit'],sources['candidate']['commit'],'--','steinerpy','benchmarks/pace2018.py','benchmarks/stp_parser.py'])
    for name,digest in selection['manifest_sha256'].items():
        if sha(args.reference_dir/name)!=digest:raise ValueError('Official reference manifest checksum differs')
    config=selection['optional_diagnostic'] if args.stage=='dp11' else selection['primary']
    requested=set(args.case or config['cases'])
    if not requested<=set(config['cases']):raise ValueError('Requested cases are outside this predeclared stage')
    if args.case and args.stage!='constructor':raise ValueError('Solve stages must run the full predeclared matrix')
    cases=[]
    for case in selection['cases']:
        if case['id'] not in requested:continue
        path=Path(local[case['id']]).resolve()
        if sha(path)!=case['sha256']:raise ValueError('Input checksum differs')
        with (args.reference_dir/f"track{case['track']}.csv").open() as stream:
            ref=next(r for r in csv.DictReader(stream) if r['paceName'].strip()==case['instance'])
        if (float(ref.get('opt',ref.get('lower'))),float(ref.get('opt',ref.get('upper')))) != (case['reference_lower'],case['reference_upper']):raise ValueError('Reference bounds differ')
        cases.append(dict(case,path=str(path),instance_sha256=case['sha256']))
    ceilings={c['id']:config.get('dp_terminal_ceiling_by_case',{}).get(c['id'],config['dp_terminal_ceiling']) for c in cases}
    environment=dict(python=sys.version,platform=platform.platform(),packages={p:metadata.version(p) for p in ('networkx','numpy','scipy','highspy','psutil')},thread_environment_common=THREAD_ENV,dp_terminal_ceiling_by_case=ceilings,
        other_steinerpy_variables_removed=sorted(k for k in os.environ if k.startswith('STEINERPY_') and k not in THREAD_ENV and k!='STEINERPY_DW_MAX_TERMINALS'),
        driver_sha256=sha(__file__),selection_sha256=sha(args.selection),
        candidate_source_diff_sha256=hashlib.sha256(candidate_patch).hexdigest())
    write(args.output/'environment.json',environment)
    rows=[]
    for case in cases:
        for repeat in range(1,2 if args.stage=='constructor' else 3):
            for label in ('baseline','candidate') if repeat==1 else ('candidate','baseline'):
                while (args.output/'PAUSE').exists():time.sleep(1)
                identity=dict(environment,source=sources[label],stage=args.stage,rule_symbol=args.rule_symbol,rule_result_kind=args.rule_result_kind,
                    thread_environment=dict(THREAD_ENV,STEINERPY_DW_MAX_TERMINALS=str(ceilings[case['id']])),
                    input_sha256=case['sha256'],decompose=False,preprocess=True,dual_ascent=False,time_limit=30,rss_gib=4)
                rows.append(supervise(args,case,label,repeat,identity));write(args.output/'results.json',rows)


if __name__=='__main__':main()
