"""One external15-second constructor diagnostic; no in-process timeout handler."""
import hashlib,json,os,signal,subprocess,sys,time
from pathlib import Path
P=Path('/private/tmp/steinerpy-track3-reduction-evaluation/probe199')
P.mkdir(exist_ok=True)
def write(name,value):
 p=P/name;t=p.with_suffix('.tmp');t.write_text(json.dumps(value,indent=2)+'\n');t.replace(p)
if sys.argv[1:]==['--worker']:
 import logging
 logging.disable(logging.CRITICAL)
 import networkx as nx
 import steinerpy.graph_reducer as r
 from steinerpy import SteinerProblem
 from benchmarks.stp_parser import read_stp
 start=time.monotonic();events=[];stats={}
 def save():write('checkpoint.json',dict(events=events,networkx=stats))
 for name in ('_structural_fixpoint','_adjacent_terminal_pass','_voronoi2','_terminal_mst','_bottleneck_from_mst','_sl_pass','_nv_pass','special_distance_deletions','long_edge_deletions','bound_based_deletions','_sph_upper_bound','_pseudo_eliminate_pass'):
  old=getattr(r,name)
  def wrap(*a,_old=old,_name=name,**kw):
   events.append(dict(phase=_name,event='start',elapsed=time.monotonic()-start));save()
   value=_old(*a,**kw)
   events.append(dict(phase=_name,event='end',elapsed=time.monotonic()-start));save()
   return value
  setattr(r,name,wrap)
 for name in ('multi_source_dijkstra_path','shortest_path'):
  old=getattr(nx,name);stats[name]=dict(entered=0,completed=0,seconds=0.0)
  def wrap(*a,_old=old,_name=name,**kw):
   s=stats[_name];s['entered']+=1
   if s['entered']==1:save()
   t=time.monotonic();value=_old(*a,**kw);s['seconds']+=time.monotonic()-t;s['completed']+=1
   if s['completed']==1 or s['completed']%100==0:save()
   return value
  setattr(nx,name,wrap)
 events.append(dict(phase='parse',event='start',elapsed=time.monotonic()-start));save()
 g,groups=read_stp('/private/tmp/steinerpy-pace-inputs/Track3/instance199.gr')
 problem=SteinerProblem(g,groups,preprocess=True,dual_ascent=False)
 events.append(dict(phase='complete',event='end',elapsed=time.monotonic()-start));save()
else:
 import psutil
 root=Path('/private/tmp/steinerpy-postmerge-baseline')
 env={k:v for k,v in os.environ.items() if not k.startswith('STEINERPY_')}
 threads=dict.fromkeys(('STEINERPY_THREADS','STEINERPY_REDUCE_JOBS','STEINERPY_ASCENT_JOBS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'),'1')
 env.update(threads,PYTHONDONTWRITEBYTECODE='1',PYTHONHASHSEED='0',STEINERPY_DW_MAX_TERMINALS='10',PYTHONPATH=str(root))
 begin=time.monotonic();peak=0;reason=None
 with (P/'worker.log').open('w') as log:
  child=subprocess.Popen([sys.executable,__file__,'--worker'],cwd=P,env=env,stdout=log,stderr=log,start_new_session=True)
  proc=psutil.Process(child.pid)
  while child.poll() is None:
   try:peak=max(peak,proc.memory_info().rss)
   except psutil.NoSuchProcess:pass
   if peak>4*1024**3:reason='sampled_rss_limit'
   elif time.monotonic()-begin>=15:reason='timeout'
   if reason:
    try:os.killpg(child.pid,signal.SIGKILL)
    except ProcessLookupError:pass
    child.wait();break
   time.sleep(.05)
 result=dict(status=reason or ('completed' if child.returncode==0 else 'worker_exit'),returncode=child.returncode,
  wall_seconds=time.monotonic()-begin,sampled_peak_rss_mb=peak/1024**2,guard_gib=4,wall_cap_seconds=15,rss_poll_seconds=.05,
  hard_address_space_limit=False,source_commit=subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip(),
  source_sha256=hashlib.sha256((root/'steinerpy/graph_reducer.py').read_bytes()).hexdigest(),
  input_sha256=hashlib.sha256(Path('/private/tmp/steinerpy-pace-inputs/Track3/instance199.gr').read_bytes()).hexdigest(),
  driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),thread_environment=threads,
  checkpoint=json.loads((P/'checkpoint.json').read_text()) if (P/'checkpoint.json').exists() else None)
 write('result.json',result);print(json.dumps(result,indent=2))
