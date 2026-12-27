"""Six fresh constructor-only observations; no solves or changed solver source."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import measure

COMMITS = {
    'baseline': '99a14a48d1bf883db48d8945c8084425053b6021',
    'ntd3': '7ea26c5945ac556aaddb9051cbef88308747ed83',
    'bnd': '0c223bffa2d28a8f92e0c6da60394c1c89df77c6',
}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('baseline','ntd3','bnd','input','selection','output'):
        p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    selection=json.loads(a.selection.read_text())
    case=next(c for c in selection['cases'] if c['id']=='track3-007')
    assert measure.sha(a.input)==case['sha256']
    case=dict(case,path=str(a.input.resolve()),instance_sha256=case['sha256'])
    sources={k:measure.source_identity(getattr(a,k)) for k in COMMITS}
    assert {k:v['commit'] for k,v in sources.items()}==COMMITS
    env=dict(measure.THREAD_ENV,STEINERPY_DW_MAX_TERMINALS='10')
    protocol=dict(case_id=case['id'],selection='largest original graph among unchanged T3/002–008',
        repetitions=2,order=[['baseline','ntd3','bnd'],['bnd','ntd3','baseline']],
        stage='constructor only; preprocess=True; dual_ascent=False',
        wall_cap_seconds=30,rss_guard_gib=4,rss_poll_seconds=.05,
        sources=sources,thread_environment=env,python=measure.sys.version,platform=measure.platform.platform(),
        packages={p:measure.metadata.version(p) for p in ('networkx','numpy','scipy','highspy','psutil')},driver_sha256=measure.sha(__file__),
        shared_driver_sha256=measure.sha(measure.__file__),selection_sha256=measure.sha(a.selection),
        input_sha256=case['sha256'])
    measure.write(a.output/'protocol.json',protocol)
    rows=[]
    for repeat,order in enumerate(protocol['order'],1):
        for label in order:
            a.stage='constructor';a.rule_symbol='bound_based_deletions'
            a.rule_result_kind='node-edge-certificates'
            identity=dict(protocol,source=sources[label],rule_symbol=a.rule_symbol,
                          rule_result_kind=a.rule_result_kind)
            rows.append(measure.supervise(a,case,label,repeat,identity))
            measure.write(a.output/'results.json',rows)
    assert len(rows)==6 and len({(r['label'],r['repeat']) for r in rows})==6

if __name__=='__main__':main()
