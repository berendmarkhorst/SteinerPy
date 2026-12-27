"""Reproduce the two targeted solve suites and the separately labelled diagnostics."""
import argparse,json,subprocess,sys
from pathlib import Path
P=Path(__file__).resolve().parent
p=argparse.ArgumentParser(description=__doc__)
for k in ('baseline','ntd3','bnd','inputs','output'):p.add_argument('--'+k,type=Path,required=True)
a=p.parse_args()
for k in ('baseline','ntd3','bnd','inputs','output'):setattr(a,k,getattr(a,k).resolve())
a.output.mkdir(parents=True,exist_ok=True)
local={f'track3-{i:03d}':str(a.inputs/'Track3'/f'instance{i:03d}.gr') for i in (1,7,9)}
input_map=a.output/'input-map.json';input_map.write_text(json.dumps(local))
def run(script,*args):subprocess.run([sys.executable,str(P/script),*map(str,args)],check=True)
for label,checkout,selection,symbol,kind in [
 ('ntd3',a.ntd3,'ntd3-selection.json','_pseudo_eliminate_pass','mutating-pass'),
 ('bnd',a.bnd,'bnd-selection.json','bound_based_deletions','node-edge-certificates')]:
 run('measure.py','--baseline',a.baseline,'--candidate',checkout,'--selection',P/selection,
     '--input-map',input_map,'--reference-dir',a.inputs,'--output',a.output/label,
     '--stage','exact','--rule-symbol',symbol,'--rule-result-kind',kind)
run('constructor_overhead.py','--baseline',a.baseline,'--ntd3',a.ntd3,'--bnd',a.bnd,
    '--input',a.inputs/'Track3/instance007.gr','--selection',P/'selection.json','--output',a.output/'overhead007')
run('constructor_schedule.py','--baseline',a.baseline,'--candidate',a.bnd,
    '--input',a.inputs/'Track3/instance009.gr','--selection',P/'bnd-selection.json','--output',a.output/'schedule009')
run('bound_noop_probe.py','--checkout',a.bnd,'--input',a.inputs/'Track3/instance199.gr','--output',a.output/'noop199')
run('probe199/reproduce.py','--baseline',a.baseline,'--input',a.inputs/'Track3/instance199.gr','--output',a.output/'probe199')
