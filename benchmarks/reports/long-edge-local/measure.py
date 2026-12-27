"""Local core experiments reusing the frozen, audited PACE process supervisor.

Stages: screen the predeclared pool; pair long-edge variants; evaluate explicit
DP11 on the baseline; finally confirm an evidence-supported default change.
"""
import argparse
import csv
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time
from types import SimpleNamespace

import supervisor

HERE = Path(__file__).resolve().parent
BASELINE = Path('/private/tmp/steinerpy-postmerge-baseline')
REDUCTION = Path('/private/tmp/steinerpy-reduction-core')
DP = Path('/private/tmp/steinerpy-dp-core-dispatch')
POOL = Path('/private/tmp/steinerpy-dp-inputs')
OLD_INPUTS = Path('/private/tmp/steinerpy-pace-inputs')
MANIFEST_HASHES = {
    'track1.csv':'a528be515e4d77abf3ef968989f619a62ab5eddc61f099a874c6f8527c39fdaa',
    'track2.csv':'e96d8d4450db97d67f3e1000c4653fa8330d98ba9ddcaa9a8db9667b0f78ede6',
    'track3.csv':'39f91cc4f7fc8fc3e807a0a483983187a420384ed6031827c28ff4df97c07632',
}
supervisor.BRANCHES.update(baseline='postmerge99a14a4', **{
    'long-edge':'codex/reduction-terminal-core',
    'explicit11':'postmerge99a14a4-with-explicit-DP11',
    'default11':'codex/dp-core-dispatch',
})


def load_case(entry):
    track = int(entry['case'][5])
    instance = Path(entry['case']).name
    manifest = OLD_INPUTS/f'track{track}.csv'
    assert supervisor.sha256(manifest) == MANIFEST_HASHES[manifest.name]
    with manifest.open(newline='') as stream:
        ref = next(r for r in csv.DictReader(stream) if r['paceName'].strip() == instance)
    path = Path(entry['path'])
    assert supervisor.sha256(path) == entry['sha256']
    return dict(id=f'track{track}-{instance[8:11]}', track=track, instance=instance,
                path=str(path), sha256=entry['sha256'], instance_sha256=entry['sha256'],
                reference_lower=float(ref.get('opt', ref.get('lower'))),
                reference_upper=float(ref.get('opt', ref.get('upper'))), prior_known=False)


def worker(request_path):
    request = json.loads(Path(request_path).read_text())
    progress = Path(request['progress'])
    import steinerpy
    import steinerpy.dreyfus_wagner as dw
    from steinerpy import SteinerProblem
    from benchmarks.stp_parser import read_stp
    from benchmarks import pace2018
    stats = dict(dp_environment=os.environ.get('STEINERPY_DW_MAX_TERMINALS'),
                 effective_terminal_limit=dw.dw_max_terminals(), dp_executed=False)
    original_init = SteinerProblem.__init__
    original_dp = dw.dreyfus_wagner

    def initialize(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        stats.update(reduced_terminals=len(set(self.terminal_groups[0])),
                     reduced_nodes=len(self.graph), reduced_edges=self.graph.number_of_edges(),
                     fixed_cost=self._fixed_cost(), dp_eligible=self._dw_eligible(),
                     reduced_graph_sha256=hashlib.sha256(json.dumps(
                         list(self.graph.edges(data=self.weight, default=1))).encode()).hexdigest())
        supervisor.write_json(progress.parent/'instrumentation.json', stats)

    def solve_dp(*args, **kwargs):
        stats['dp_executed'] = True
        supervisor.write_json(progress.parent/'instrumentation.json', stats)
        return original_dp(*args, **kwargs)

    SteinerProblem.__init__ = initialize
    dw.dreyfus_wagner = solve_dp
    if request['config'] == 'screen':
        began = time.monotonic()
        graph, groups = read_stp(request['case']['path'])
        problem = SteinerProblem(graph, groups, preprocess=True, dual_ascent=False)
        if stats['reduced_terminals'] > 10:
            import networkx as nx
            blocks = list(nx.biconnected_components(problem.graph))
            demands = problem._block_demanded_terminals(blocks, set(problem.terminal_groups[0]))
            useful = [i for i, terms in demands.items() if len(terms) >= 2]
            stats['block_diagnostic'] = dict(blocks=len(blocks), demanded_blocks=len(useful),
                largest_demanded_terminal_set=max((len(demands[i]) for i in useful), default=0),
                largest_demanded_block_nodes=max((len(blocks[i]) for i in useful), default=0))
            supervisor.write_json(progress.parent/'instrumentation.json', stats)
        supervisor.write_json(progress, dict(request['case'], phase='complete', status='screened',
            feasible=False, nodes=len(graph), edges=graph.number_of_edges(), terminals=len(groups[0]),
            reduced_nodes=len(problem.graph), reduced_edges=problem.graph.number_of_edges(),
            screen_seconds=time.monotonic()-began,
            peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2 if sys.platform=='darwin' else 1024)))
    else:
        supervisor.worker(request_path)


def run(stage):
    pool = json.loads((POOL/'manifest.json').read_text())
    cases = [load_case(entry) for entry in pool['cases']]
    if stage == 'screen':
        path = OLD_INPUTS/'Track3/instance001.gr'
        cases.append(load_case(dict(case='Track3/instance001.gr',path=str(path),sha256=supervisor.sha256(path))))
        cases[-1]['prior_known']=True
    if stage == 'long-edge':
        cases = []
        for name in ('Track1/instance001.gr','Track1/instance052.gr','Track2/instance001.gr'):
            path = OLD_INPUTS/name
            cases.append(load_case(dict(case=name,path=str(path),sha256=supervisor.sha256(path))))
    elif stage.startswith('dp-'):
        screen = json.loads((HERE/'screen/results.json').read_text())
        sizes = {row['id']:row['instrumentation'] for row in screen if row['status']=='screened'}
        retained = {name for name, info in sizes.items() if info['reduced_terminals']==11}
        # Controls are selected by reduced size, never by solve performance.
        for count in (10,12):
            candidates = [c for c in cases if sizes.get(c['id'],{}).get('reduced_terminals')==count]
            if candidates:
                retained.add(min(candidates,key=lambda c:(sizes[c['id']]['reduced_nodes'],c['id']))['id'])
                retained.add(max(candidates,key=lambda c:(sizes[c['id']]['reduced_nodes'],c['id']))['id'])
        cases = [c for c in cases if c['id'] in retained]
        path = OLD_INPUTS/'Track3/instance001.gr'
        cases.append(load_case(dict(case='Track3/instance001.gr',path=str(path),sha256=supervisor.sha256(path))))
        cases[-1]['prior_known']=True
    output = HERE/stage
    output.mkdir(exist_ok=True)
    screen_failures = ([{k:row.get(k) for k in ('id','status','phase','error')}
                        for row in screen if row['status']!='screened'] if stage.startswith('dp-') else [])
    supervisor.write_json(output/'selection.json',dict(stage=stage,cases=cases,pool_commit=pool['commit'],
        screen_failures=screen_failures, selection_rule='All successfully screened reduced11 cores; smallest/largest reduced10/12 controls by node count; prior-knownT3/001 separately labelled'))
    args = SimpleNamespace(output=output,time_limit=30,rss_gb=4,scip_binary=None)
    labels = {'screen':['baseline'],'long-edge':['baseline','long-edge'],
              'dp-pilot':['baseline','explicit11'],'dp-default':['baseline','default11']}[stage]
    checkouts = {'baseline':BASELINE,'long-edge':REDUCTION,'explicit11':BASELINE,'default11':DP}
    rows = []
    packages = {name:metadata.version(name) for name in ('networkx','numpy','scipy','highspy','psutil')}
    for case in cases:
        for repeat in range(1,2 if stage=='screen' else 3):
            for label in labels if repeat%2 else labels[::-1]:
                while (HERE/'PAUSE').exists():
                    time.sleep(1)
                checkout=checkouts[label]
                os.environ.pop('STEINERPY_DW_MAX_TERMINALS',None)
                supervisor.THREAD_ENV.pop('STEINERPY_DW_MAX_TERMINALS',None)
                if stage in ('screen','long-edge'):
                    supervisor.THREAD_ENV['STEINERPY_DW_MAX_TERMINALS']='10'
                elif label=='explicit11':
                    supervisor.THREAD_ENV['STEINERPY_DW_MAX_TERMINALS']='11'
                identity=dict(source_commit=subprocess.check_output(['git','-C',str(checkout),'rev-parse','HEAD'],text=True).strip(),
                    source_hashes={name:supervisor.sha256(checkout/'steinerpy'/name) for name in ('graph_reducer.py','objects.py','dreyfus_wagner.py')},
                    wrapper_sha256=supervisor.sha256(__file__),supervisor_sha256=supervisor.sha256(HERE/'supervisor.py'),
                    reference_manifest_sha256=MANIFEST_HASHES,pool_manifest_sha256=supervisor.sha256(POOL/'manifest.json'),
                    selection_sha256=supervisor.sha256(output/'selection.json'),
                    dataset_commit=pool['commit'],input_sha256=case['sha256'],python=sys.version,platform=platform.platform(),packages=packages,
                    thread_environment=dict(supervisor.THREAD_ENV),dp_environment=supervisor.THREAD_ENV.get('STEINERPY_DW_MAX_TERMINALS'),
                    time_limit=30,rss_gb=4)
                row=supervisor.supervise(checkout,label,stage,'screen' if stage=='screen' else 'highs',repeat,case,args,identity)
                if not row.get('feasible'):
                    row.pop('reported_lower_bound',None)
                    supervisor.write_json(output/f"{stage}-{case['id']}-{label}-r{repeat}"/'result.json',row)
                rows.append(row)
                supervisor.write_json(output/'results.json',rows)


if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--worker':
        worker(sys.argv[2])
    else:
        parser=argparse.ArgumentParser(description=__doc__)
        parser.add_argument('stage',choices=['screen','long-edge','dp-pilot','dp-default'])
        run(parser.parse_args().stage)
