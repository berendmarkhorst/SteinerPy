"""Constructor-only scheduling diagnostic: disable the 1% progress stop in BOTH sources."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import measure


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--worker',type=Path)
    for key in ('baseline','candidate','input','selection','output'):p.add_argument('--'+key,type=Path)
    a=p.parse_args()
    if a.worker:
        import steinerpy.graph_reducer as r
        original_install=measure.install_instrumentation
        def install(directory,symbol,kind):
            stats=original_install(directory,symbol,kind)
            stats.update(original_heavy_min_progress=r._HEAVY_MIN_PROGRESS,heavy_min_progress=0,
                         heavy_max_rounds=r._HEAVY_MAX_ROUNDS,upper_bounds=[],radius_sums=[])
            r._HEAVY_MIN_PROGRESS=0
            old_upper=r._sph_upper_bound;old_radii=r._voronoi_radii
            def upper(*args,**kwargs):
                value=old_upper(*args,**kwargs);stats['upper_bounds'].append(value);return value
            def radii(*args,**kwargs):
                value=old_radii(*args,**kwargs)
                stats['radius_sums'].append(sum(sorted(value.values())[:-2]));return value
            r._sph_upper_bound=upper;r._voronoi_radii=radii
            return stats
        measure.install_instrumentation=install
        return measure.worker(a.worker)
    import psutil
    a.output.mkdir(parents=True,exist_ok=True)
    case=next(c for c in json.loads(a.selection.read_text())['cases'] if c['id']=='track3-009')
    assert measure.sha(a.input)==case['sha256']
    case=dict(case,path=str(a.input.resolve()),instance_sha256=case['sha256'])
    sources={k:measure.source_identity(getattr(a,k)) for k in ('baseline','candidate')}
    assert sources['baseline']['commit']=='99a14a48d1bf883db48d8945c8084425053b6021'
    assert sources['candidate']['commit']=='0c223bffa2d28a8f92e0c6da60394c1c89df77c6'
    common=dict(source=sources,driver_sha256=measure.sha(__file__),shared_driver_sha256=measure.sha(measure.__file__),
        thread_environment=dict(measure.THREAD_ENV,STEINERPY_DW_MAX_TERMINALS='10'),input_sha256=case['sha256'],
        python=sys.version,platform=measure.platform.platform(),packages={p:measure.metadata.version(p) for p in ('networkx','numpy','scipy','highspy','psutil')},
        modified_schedule='in-process _HEAVY_MIN_PROGRESS=0 in both arms; default max10 rounds retained',
        scope='two constructor-only diagnostic workers; not a speed or solve comparison',wall_cap_seconds=30,rss_guard_gib=4,rss_poll_seconds=.05)
    measure.write(a.output/'protocol.json',common);rows=[]
    for label in ('baseline','candidate'):
        directory=a.output/label;directory.mkdir(exist_ok=True)
        request=dict(case=case,checkout=str(getattr(a,label).resolve()),stage='constructor',rule_symbol='bound_based_deletions',rule_result_kind='node-edge-certificates',progress=str((directory/'progress.json').resolve()))
        measure.write(directory/'request.json',request)
        env={k:v for k,v in os.environ.items() if not k.startswith('STEINERPY_')}
        env.update(common['thread_environment'],PYTHONPATH=request['checkout'])
        start=time.monotonic();peak=0;reason=None
        with (directory/'worker.log').open('w') as log:
            child=subprocess.Popen([sys.executable,__file__,'--worker',str((directory/'request.json').resolve())],cwd=directory,env=env,stdout=log,stderr=log,start_new_session=True)
            proc=psutil.Process(child.pid)
            while child.poll() is None:
                try:peak=max(peak,proc.memory_info().rss)
                except psutil.NoSuchProcess:pass
                if peak>4*1024**3:reason='sampled_rss_limit'
                elif time.monotonic()-start>=30:reason='timeout'
                if reason:
                    try:os.killpg(child.pid,signal.SIGKILL)
                    except ProcessLookupError:pass
                    child.wait();break
                time.sleep(.05)
        row=json.loads((directory/'progress.json').read_text()) if (directory/'progress.json').exists() else {}
        row.update(label=label,wall_seconds=time.monotonic()-start,sampled_peak_rss_mb=peak/1024**2,returncode=child.returncode,
                   hard_address_space_limit=False,protocol=common)
        if reason or child.returncode:row['status']=reason or 'worker_exit'
        if (directory/'instrumentation.json').exists():row['instrumentation']=json.loads((directory/'instrumentation.json').read_text())
        measure.write(directory/'result.json',row);rows.append(row);measure.write(a.output/'results.json',rows)
        print(json.dumps({k:row.get(k) for k in ('label','status','wall_seconds','reduced_nodes','reduced_edges','reduced_terminals')}),flush=True)

if __name__=='__main__':main()
