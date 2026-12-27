"""Read-only measurements of existing T3 constructors and missing local certificates."""
import collections, hashlib, heapq, itertools, json, os, pathlib, subprocess, sys, time
ROOT=pathlib.Path(__file__).resolve().parent
BASE=pathlib.Path('/private/tmp/steinerpy-postmerge-baseline')
FILES=sorted(list(pathlib.Path('/private/tmp/steinerpy-pace-inputs/Track3').glob('*.gr'))+list(pathlib.Path('/private/tmp/steinerpy-dp-inputs/Track3').glob('*.gr')))
sha=lambda p: hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()

def graph_stats(G,T):
 c=collections.Counter(float(a.get('weight',1)) for _,_,a in G.edges(data=True))
 return dict(nodes=len(G),edges=G.number_of_edges(),terminals=len(T),nonterminal_degrees=dict(sorted(collections.Counter(G.degree(v) for v in G if v not in T).items())),terminal_degrees=dict(sorted(collections.Counter(G.degree(v) for v in T).items())),weight_counts=c.most_common(10),distinct_weights=len(c),terminal_terminal_edges=sum(u in T and v in T for u,v in G.edges()))

def worker(path):
 import logging
 logging.disable(logging.CRITICAL)
 import steinerpy.graph_reducer as red
 from steinerpy import SteinerProblem
 from benchmarks.stp_parser import read_stp
 G,groups=read_stp(path);T=set(groups[0]);out=dict(instance=path.name,input_sha256=sha(path),source_commit=subprocess.check_output(['git','-C',str(BASE),'rev-parse','HEAD'],text=True).strip(),source_sha256=sha(BASE/'steinerpy/graph_reducer.py'),original=graph_stats(G,T),passes={})
 if path.name=='instance199.gr':
  out['note']='Original structure only; default constructor previously exceeded30s.'
  print(json.dumps(out));return
 for name in ('_adjacent_terminal_pass','_sl_pass','_nv_pass','special_distance_deletions','long_edge_deletions','bound_based_deletions','_pseudo_eliminate_pass'):
  old=getattr(red,name);out['passes'][name]=dict(calls=0,seconds=0,nonempty=0,nodes_removed=0,edges_removed=0)
  def wrapper(*args,_old=old,_name=name,**kwargs):
   n,m=len(args[0]),args[0].number_of_edges();start=time.monotonic();result=_old(*args,**kwargs);d=out['passes'][_name];d['calls']+=1;d['seconds']+=time.monotonic()-start;d['nonempty']+=bool(result if _name!='bound_based_deletions' else result[0] or result[1]);d['nodes_removed']+=n-len(args[0]);d['edges_removed']+=m-args[0].number_of_edges();return result
  setattr(red,name,wrapper)
 start=time.monotonic();p=SteinerProblem(G,groups,preprocess=True,dual_ascent=False);out['preprocess_seconds']=time.monotonic()-start;G=p.graph;T=set(p.terminal_groups[0]);out['reduced']=graph_stats(G,T);out['fixed_cost']=p._fixed_cost()
 ordered=red.OrderedSet(p.terminal_groups[0]);vor=red._voronoi2(G,ordered,'weight');mst=red._terminal_mst(G,ordered,vor[0],vor[1],'weight');bott=red._bottleneck_from_mst(mst,ordered);ws=sorted((d['weight'] for _,_,d in mst.edges(data=True)),reverse=True);W2=sum(ws[:2])
 out['terminal_mst_largest']=ws[:5];out['local_degree3']=dict(total=0,global_pass=0,sd_local_pass=0,sd_local_new=0,direct_plus_sd_new=0,examples=[])
 count=out['local_degree3']
 for v in G:
  if v in T or G.degree(v)!=3 or len(G[v])!=3:continue
  count['total']+=1;nbr=list(G[v]);star=sum(G[v][u].get('weight',1) for u in nbr);global_ok=len(ws)>=2 and W2<=star+1e-9;count['global_pass']+=global_ok
  sd=[red._sd_bound(a,b,vor,bott) for a,b in itertools.combinations(nbr,2)];local=sum(sorted(sd)[:2]);ok=local<=star+1e-9;count['sd_local_pass']+=ok;count['sd_local_new']+=ok and not global_ok
  direct=[min(d,G[a][b].get('weight',1) if G.has_edge(a,b) else float('inf')) for (a,b),d in zip(itertools.combinations(nbr,2),sd)];combined=sum(sorted(direct)[:2]);direct_ok=combined<=star+1e-9;count['direct_plus_sd_new']+=direct_ok and not global_ok
  if direct_ok and not global_ok and len(count['examples'])<5:count['examples'].append(dict(vertex=v,neighbors=nbr,star_cost=star,global_W2=W2,sd=sd,local_mst=local,with_direct_mst=combined))
 # A cheap, independent dominance count: direct star substitution, no mutation.
 dominated=[]
 for v in G:
  if v in T:continue
  nv=set(G[v]);
  if not nv:continue
  pivot=min(nv,key=lambda x:len(G[x]));candidates=set(G[pivot])|{pivot}
  for u in candidates:
   if u==v:continue
   if all(w==u or (G.has_edge(u,w) and G[u][w].get('weight',1)<=G[v][w].get('weight',1)) for w in nv):
    dominated.append((v,u));break
 out['direct_dominated_nonterminals']=dict(count=len(dominated),examples=dominated[:8])
 print(json.dumps(out))

if sys.argv[1:2]==['--worker']:
 worker(pathlib.Path(sys.argv[2]))
else:
 env=os.environ.copy();env.update(PYTHONPATH=str(BASE),PYTHONDONTWRITEBYTECODE='1',PYTHONHASHSEED='0',STEINERPY_THREADS='1',STEINERPY_REDUCE_JOBS='1',STEINERPY_ASCENT_JOBS='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
 rows=[]
 for path in FILES:
  try:
   p=subprocess.run([sys.executable,__file__,'--worker',str(path)],env=env,cwd=ROOT,capture_output=True,text=True,timeout=15,check=True);row=json.loads(p.stdout)
  except subprocess.TimeoutExpired:row=dict(instance=path.name,status='15s_diagnostic_timeout')
  except subprocess.CalledProcessError as e:row=dict(instance=path.name,status='error',stderr=e.stderr)
  rows.append(row);(ROOT/'structure-results.json').write_text(json.dumps(rows,indent=2)+'\n');print(json.dumps(row),flush=True)
