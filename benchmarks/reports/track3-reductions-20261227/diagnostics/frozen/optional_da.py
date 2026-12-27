"""Fresh-process, 15-second constructor-only optional-DA diagnostics."""
import collections,hashlib,json,os,pathlib,subprocess,sys,time
P=pathlib.Path(__file__).resolve().parent;BASE=pathlib.Path('/private/tmp/steinerpy-postmerge-baseline');sha=lambda p:hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def worker(path):
 import logging
 logging.disable(logging.CRITICAL)
 import steinerpy.dual_ascent as da
 from steinerpy import SteinerProblem
 from benchmarks.stp_parser import read_stp
 row=dict(instance=path.name,input_sha256=sha(path),source_commit=subprocess.check_output(['git','-C',str(BASE),'rev-parse','HEAD'],text=True).strip(),source_hashes={n:sha(BASE/'steinerpy'/n) for n in ('objects.py','graph_reducer.py','dual_ascent.py')},phase='parse',da_reduce=True,bound_based=True);progress=P/(path.stem+'-da-progress.json');start=time.monotonic()
 def checkpoint():progress.write_text(json.dumps(row,indent=2)+'\n')
 def stats(G,groups):
  terms=set(groups[0]);profit={};sources=set()
  for t in groups[0]:
   inc=sorted(G[t].items(),key=lambda x:x[1].get('weight',1))
   if len(inc)<2:continue
   v,a=inc[0];value=inc[1][1].get('weight',1)-a.get('weight',1)
   if v not in terms and value>0:profit[v]=max(profit.get(v,0),value);sources.add(t)
  return dict(nodes=len(G),edges=G.number_of_edges(),terminals=len(terms),positive_profit_vertices=len(profit),profit_source_terminals=len(sources),profit_sum=sum(profit.values()),profit_range=[min(profit.values(),default=0),max(profit.values(),default=0)],weighted_graph_sha256=sha_bytes(json.dumps(list(G.edges(data='weight',default=1))).encode()))
 def sha_bytes(x):return hashlib.sha256(x).hexdigest()
 old=da.reduce_graph_with_dual_ascent
 def wrapped(graph,groups,weight,tracker,*a,**kw):
  row.update(phase='dual_ascent_reduction',before_da=stats(graph,groups),before_da_fixed_cost=tracker.fixed_cost,pre_da_seconds=time.monotonic()-start);checkpoint();out=old(graph,groups,weight,tracker,*a,**kw);row.update(after_da=stats(out,groups),after_da_fixed_cost=tracker.fixed_cost);return out
 da.reduce_graph_with_dual_ascent=wrapped
 checkpoint();G,groups=read_stp(path);row['phase']='ordinary_preprocess';checkpoint();p=SteinerProblem(G,groups,preprocess=True,dual_ascent=False,da_reduce=True);row.update(phase='complete',status='completed',elapsed_seconds=time.monotonic()-start);checkpoint();print(json.dumps(row))
if sys.argv[1:2]==['--worker']:worker(pathlib.Path(sys.argv[2]))
else:
 env=os.environ.copy();env.update(PYTHONPATH=str(BASE),PYTHONDONTWRITEBYTECODE='1',PYTHONHASHSEED='0',STEINERPY_THREADS='1',STEINERPY_REDUCE_JOBS='1',STEINERPY_ASCENT_JOBS='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
 rows=[]
 for i in range(2,9):
  path=pathlib.Path('/private/tmp/steinerpy-dp-inputs/Track3')/f'instance{i:03}.gr';start=time.monotonic()
  try:
   p=subprocess.run([sys.executable,__file__,'--worker',str(path)],env=env,cwd=P,capture_output=True,text=True,timeout=15,check=True);row=json.loads(p.stdout)
  except subprocess.TimeoutExpired:
   progress=P/(path.stem+'-da-progress.json');row=json.loads(progress.read_text()) if progress.exists() else {'instance':path.name};row['status']='external_15s_timeout'
  except subprocess.CalledProcessError as e:row=dict(instance=path.name,status='error',stderr=e.stderr)
  row.update(outer_elapsed_seconds=time.monotonic()-start,outer_limit_seconds=15,script_sha256=sha(__file__));rows.append(row);(P/'optional-da-results.json').write_text(json.dumps(rows,indent=2)+'\n');print(json.dumps(row),flush=True)
