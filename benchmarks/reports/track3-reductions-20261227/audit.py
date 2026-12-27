"""Check packaged identities and original-edge certificates without running a solver."""
import argparse,gzip,hashlib,json,sys
from pathlib import Path
import measure
P=Path(__file__).resolve().parent
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--checkout',type=Path,required=True);p.add_argument('--inputs',type=Path,required=True)
a=p.parse_args();sys.path.insert(0,str(a.checkout.resolve()))
from benchmarks.stp_parser import read_stp
bundle=json.loads(gzip.decompress((P/'results.json.gz').read_bytes()))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
counts={'ntd3-final':8,'bnd-final':4,'overhead007':6,'schedule009':2}
accepted=0
for suite,count in counts.items():
 rows=bundle['suites'][suite]['rows'];assert len(rows)==count
 assert len({(r['id'],r['label'],r.get('repeat')) for r in rows})==count
 for row in rows:
  identity=row.get('run_identity',row.get('protocol'))
  if 'driver_sha256' in identity:
   driver='constructor_schedule.py' if suite=='schedule009' else ('constructor_overhead.py' if suite=='overhead007' else 'measure.py')
   assert sha(P/driver)==identity['driver_sha256']
  path=a.inputs/f"Track{row['track']}"/row['instance'];assert sha(path)==row['instance_sha256']
  if row.get('feasible'):
   graph,groups=read_stp(path)
   result=measure.validate(graph,groups[0],row['solution_edges'],row['objective'],row['gap'],row['reference_lower'],row['reference_upper'])
   assert result['solver_proven_optimal']==row['solver_proven_optimal'];accepted+=1
  else:
   assert not any(k in row for k in measure.SCORED)
assert accepted==4
for suite,selection in [('ntd3-final','ntd3-selection.json'),('bnd-final','bnd-selection.json')]:
 assert bundle['suites'][suite]['environment.json']['selection_sha256']==sha(P/selection)
 selection=json.loads((P/selection).read_text())
 for name,digest in selection['manifest_sha256'].items():assert sha(a.inputs/name)==digest
probe=json.loads((P/'probe199/result.json').read_text())
assert sha(P/'probe199/executed.py')==probe['driver_sha256']
assert sha(a.inputs/'Track3/instance199.gr')==probe['input_sha256']
print('Checked20 unique observations,4 original-edge optimal-tree certificates, source-driver identities and input/reference hashes; no solves run.')
