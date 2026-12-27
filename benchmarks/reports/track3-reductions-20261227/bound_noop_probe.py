"""Stop at the first BND call; inspect a sufficient no-op condition without an SPH call."""
import argparse
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import time
import measure


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('checkout','input','output'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--worker',action='store_true');a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    if a.worker:
        import logging
        logging.disable(logging.CRITICAL)
        import networkx as nx
        import steinerpy
        import steinerpy.graph_reducer as r
        from benchmarks.stp_parser import read_stp
        from steinerpy import SteinerProblem
        assert Path(steinerpy.__file__).resolve().is_relative_to(a.checkout.resolve()/'steinerpy')
        start=time.monotonic()
        class Captured(BaseException):pass
        def stop_before_upper(graph,terminals,weight,vor,tmst=None,eps=1e-9):
            entered=time.monotonic();d1,b1,d2,_=vor
            radius=r._voronoi_radii(graph,d1,b1,weight)
            rad=sum(sorted(radius[t] for t in terminals)[:len(terminals)-2])
            regions=nx.Graph();regions.add_nodes_from(terminals)
            for u,v,attr in graph.edges(data=True):
                c=attr.get(weight,1);assert 0<c<float('inf')
                if b1[u]==b1[v]:continue
                q=c+min(d1[u],d1[v]);x,y=b1[u],b1[v]
                if not regions.has_edge(x,y) or q<regions[x][y]['weight']:regions.add_edge(x,y,weight=q)
            mst=nx.minimum_spanning_tree(regions,weight='weight');assert nx.is_tree(mst)
            weights=[d['weight'] for _,_,d in mst.edges(data=True)]
            total=sum(weights);node_r=max(rad,total-max(weights))
            assert total-max(weights)==r._voronoi_mst_bound(graph,terminals,d1,b1,weight)
            old_nodes=max(d1[v]+d2[v]+rad for v in graph if v not in terminals)
            new_nodes=max(d1[v]+d2[v]+node_r for v in graph if v not in terminals)
            edges=max(attr.get(weight,1)+d1[u]+d1[v]+rad for u,v,attr in graph.edges(data=True))
            result=dict(status='captured_before_upper_bound',nodes=len(graph),edges=graph.number_of_edges(),terminals=len(terminals),
                seconds_to_first_bnd=entered-start,screen_seconds=time.monotonic()-entered,
                radius_sum=rad,q_region_mst_total=total,q_region_mst_minus_largest=total-max(weights),
                max_baseline_node_bound=old_nodes,max_strengthened_node_bound=new_nodes,max_edge_bound=edges,
                baseline_noop_condition=max(old_nodes,edges)<=total,
                strengthened_noop_condition=max(new_nodes,edges)<=total,
                terminal_metric_mst_sum=sum(d['weight'] for _,_,d in tmst.edges(data=True)),
                sph_calls=0,worker_peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2 if sys.platform=='darwin' else 1024))
            measure.write(a.output/'checkpoint.json',result)
            raise Captured()
        r.bound_based_deletions=stop_before_upper
        graph,groups=read_stp(a.input)
        try:SteinerProblem(graph,groups,preprocess=True,dual_ascent=False)
        except Captured:return
        raise AssertionError('No BND call captured')
    import psutil
    source=measure.source_identity(a.checkout)
    assert source['commit']=='0c223bffa2d28a8f92e0c6da60394c1c89df77c6'
    assert measure.sha(a.input)=='efa84b4418ed315a3b78927d8906d6787abe8f927b84dd4054502b788b0f5294'
    env={k:v for k,v in os.environ.items() if not k.startswith('STEINERPY_')}
    env.update(measure.THREAD_ENV,PYTHONPATH=str(a.checkout.resolve()),STEINERPY_DW_MAX_TERMINALS='10')
    start=time.monotonic();peak=0;reason=None
    with (a.output/'worker.log').open('w') as log:
        child=subprocess.Popen([sys.executable,__file__,'--checkout',str(a.checkout.resolve()),'--input',str(a.input.resolve()),'--output',str(a.output.resolve()),'--worker'],cwd=a.output,env=env,stdout=log,stderr=log,start_new_session=True)
        proc=psutil.Process(child.pid)
        while child.poll() is None:
            try:peak=max(peak,proc.memory_info().rss)
            except psutil.NoSuchProcess:pass
            if peak>4*1024**3:reason='sampled_rss_limit'
            elif time.monotonic()-start>=15:reason='timeout'
            if reason:
                try:os.killpg(child.pid,signal.SIGKILL)
                except ProcessLookupError:pass
                child.wait();break
            time.sleep(.05)
    result=json.loads((a.output/'checkpoint.json').read_text()) if (a.output/'checkpoint.json').exists() else {}
    result.update(source=source,input_sha256=measure.sha(a.input),driver_sha256=measure.sha(__file__),
        shared_driver_sha256=measure.sha(measure.__file__),wall_seconds=time.monotonic()-start,
        sampled_peak_rss_mb=peak/1024**2,returncode=child.returncode,wall_cap_seconds=15,rss_guard_gib=4,rss_poll_seconds=.05,
        hard_address_space_limit=False,thread_environment=dict(measure.THREAD_ENV,STEINERPY_DW_MAX_TERMINALS='10'))
    if reason or child.returncode:result['status']=reason or 'worker_exit'
    measure.write(a.output/'result.json',result);print(json.dumps(result,indent=2))

if __name__=='__main__':main()
