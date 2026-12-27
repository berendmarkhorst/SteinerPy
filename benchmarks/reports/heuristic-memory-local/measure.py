import sys, time, resource, json
sys.path.insert(0,sys.argv[1])
from steinerpy.dual_ascent import _ascent
n=int(sys.argv[2]); mode=sys.argv[3]
arcs=[(i,i+1) for i in range(n-1)]; costs=dict.fromkeys(arcs,1.)
start=time.perf_counter()
kw={} if mode=='baseline' else {'cut_limit':0 if mode=='none' else 100000}
r=_ascent(arcs,0,[n-1],costs,set(range(n)),**kw)
print(json.dumps(dict(n=n,mode=mode,seconds=time.perf_counter()-start,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2,lower=r.lower_bound,memberships=sum(map(len,r.cuts)),cut_container_mib=(sys.getsizeof(r.cuts)+sum(map(sys.getsizeof,r.cuts)))/1024**2)))
