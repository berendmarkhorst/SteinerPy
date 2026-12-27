"""Constructor-only NTD3 cascade and unimplemented-bound certificate counts."""
import collections,hashlib,heapq,itertools,json,os,pathlib,subprocess,sys,time
P=pathlib.Path(__file__).resolve().parent;BASE=pathlib.Path('/private/tmp/steinerpy-postmerge-baseline');NEW=pathlib.Path('/private/tmp/steinerpy-local-bottleneck');sha=lambda p:hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def worker(path,mode):
 import logging
 logging.disable(logging.CRITICAL)
 import networkx as nx
 import steinerpy.graph_reducer as red
 from steinerpy import SteinerProblem
 from benchmarks.stp_parser import read_stp
 row=dict(instance=path.name,mode=mode,source_path=red.__file__,source_sha256=sha(red.__file__),input_sha256=sha(path),ntd_removed=0,local_ntd_removed=0);start=time.monotonic()
 old=red._pseudo_eliminate_pass
 def observe(G,T,weight,tracker,vor,bott,ws,*a,**kw):
  remove=G.remove_node
  def observed(v):
   degree=G.degree(v);cs=sorted(d.get(weight,1) for d in G[v].values());global_ok=all(len(ws)>=s-1 and sum(ws[:s-1])<=sum(cs[:s])+1e-9 for s in range(3,min(degree,len(T))+1));row['ntd_removed']+=1;row['local_ntd_removed']+=not global_ok;return remove(v)
  G.remove_node=observed
  try:return old(G,T,weight,tracker,vor,bott,ws,*a,**kw)
  finally:G.remove_node=remove
 red._pseudo_eliminate_pass=observe
 G,groups=read_stp(path);p=SteinerProblem(G,groups,preprocess=True,dual_ascent=False);G=p.graph;T=red.OrderedSet(p.terminal_groups[0]);row.update(preprocess_seconds=time.monotonic()-start,nodes=len(G),edges=G.number_of_edges(),terminals=len(T),fixed_cost=p._fixed_cost(),weighted_graph_sha256=hashlib.sha256(json.dumps(list(G.edges(data='weight',default=1))).encode()).hexdigest())
 if mode=='bounds':
  start=time.monotonic();vor=red._voronoi2(G,T,'weight');d1,b1,d2,b2=vor;tmst=red._terminal_mst(G,T,d1,b1,'weight');bott=red._bottleneck_from_mst(tmst,T);ub=red._sph_upper_bound(G,T,'weight');radii=sorted(red._voronoi_radii(G,d1,b1,'weight').get(t,float('inf')) for t in T);oldR=sum(radii[:len(T)-2]);Q=nx.Graph();Q.add_nodes_from(T)
  for u,v,d in G.edges(data=True):
   a,b=b1[u],b1[v]
   if a==b:continue
   q=d.get('weight',1)+min(d1[u],d1[v])
   if not Q.has_edge(a,b) or q<Q[a][b]['weight']:Q.add_edge(a,b,weight=q)
  tree=nx.minimum_spanning_tree(Q,weight='weight');weights=[d['weight'] for _,_,d in tree.edges(data=True)];connected=len(weights)==len(T)-1;newR=sum(weights)-max(weights,default=0) if connected else float('-inf');strongR=max(oldR,newR)
  oldnodes=[v for v in G if v not in T and d1[v]+d2[v]+oldR>ub+1e-9];newnodes=[v for v in G if v not in T and d1[v]+d2[v]+strongR>ub+1e-9]
  row['node_bnd']=dict(upper_bound=ub,old_radius_R=oldR,region_mst_R=newR,region_mst_connected=connected,old_node_certificates=len(oldnodes),new_node_certificates=len(newnodes),new_examples=newnodes[:5])
  # Four nearest distinct terminal labels; this only counts additional certificates.
  labels={};queue=[];ctr=itertools.count()
  for t in T:heapq.heappush(queue,(0.,next(ctr),t,t))
  while queue:
   dist,_,v,base=heapq.heappop(queue);lab=labels.setdefault(v,[])
   if len(lab)>=4 or any(t==base for _,t in lab):continue
   lab.append((dist,base))
   for u,d in G[v].items():
    lu=labels.get(u,[])
    if len(lu)>=4 or any(t==base for _,t in lu):continue
    heapq.heappush(queue,(dist+d.get('weight',1),next(ctr),u,base))
  def bound4(u,v):return min(max(du,bott[a][b],dv) for du,a in labels[u] for dv,b in labels[v])
  extra=0;before=0;tested=0
  for u,v,d in G.edges(data=True):
   cost=d.get('weight',1)
   if max(d1[u],d1[v])>=cost-1e-9:continue
   tested+=1;oldb=red._sd_bound(u,v,vor,bott);oldok=oldb<cost-1e-9;before+=oldok
   if not oldok and bound4(u,v)<cost-1e-9:extra+=1
  local2=local4=0
  for v in G:
   if v in T or G.degree(v)!=3 or len(G[v])!=3:continue
   nbr=list(G[v]);star=sum(d.get('weight',1) for d in G[v].values());low=[min(max(d1[a],d1[b]),G[a][b].get('weight',1) if G.has_edge(a,b) else float('inf')) for a,b in itertools.combinations(nbr,2)]
   if sum(sorted(low)[:2])>star+1e-9:continue
   b2s=[];b4s=[]
   for a,b in itertools.combinations(nbr,2):
    direct=G[a][b].get('weight',1) if G.has_edge(a,b) else float('inf');b2s.append(min(red._sd_bound(a,b,vor,bott),direct));b4s.append(min(bound4(a,b),direct))
   local2+=sum(sorted(b2s)[:2])<=star+1e-9;local4+=sum(sorted(b4s)[:2])<=star+1e-9
  row['four_labels']=dict(edge_candidates_tested=tested,existing_two_label_certificates=before,additional_edge_certificates=extra,local_degree3_two_labels=local2,local_degree3_four_labels=local4)
  row['bounds_diagnostic_seconds']=time.monotonic()-start
 print(json.dumps(row))
if sys.argv[1:2]==['--worker']:worker(pathlib.Path(sys.argv[2]),sys.argv[3])
else:
 mode=sys.argv[1];source=NEW if mode=='local' else BASE;env=os.environ.copy();env.update(PYTHONPATH=str(source),PYTHONDONTWRITEBYTECODE='1',PYTHONHASHSEED='0',STEINERPY_THREADS='1',STEINERPY_REDUCE_JOBS='1',STEINERPY_ASCENT_JOBS='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1');rows=[]
 for i in range(1,10):
  directory='/private/tmp/steinerpy-pace-inputs/Track3' if i in (1,9) else '/private/tmp/steinerpy-dp-inputs/Track3';path=pathlib.Path(directory)/f'instance{i:03}.gr'
  try:
   p=subprocess.run([sys.executable,__file__,'--worker',str(path),mode],env=env,cwd=P,capture_output=True,text=True,timeout=15,check=True);row=json.loads(p.stdout)
  except subprocess.TimeoutExpired:row=dict(instance=path.name,mode=mode,status='external_15s_timeout')
  except subprocess.CalledProcessError as e:row=dict(instance=path.name,mode=mode,status='error',stderr=e.stderr)
  row['script_sha256']=sha(__file__);rows.append(row);(P/(mode+'-results.json')).write_text(json.dumps(rows,indent=2)+'\n');print(json.dumps(row),flush=True)
