"""Audit and package the completed64-row matrix; never run a solver."""
import argparse
import collections
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import statistics
import audit
HERE=Path(__file__).resolve().parent


def metrics(rows):
    def values(key,nested=False):return [(r.get('instrumentation',{}) if nested else r).get(key) for r in rows]
    def median(key,nested=False):
        data=values(key,nested)
        return statistics.median(data) if all(v is not None for v in data) else None
    keys=('reduced_nodes','reduced_edges','reduced_terminals','reduced_zero_edges','fixed_cost','reduced_graph_sha256')
    return dict(observations=len(rows),statuses=dict(collections.Counter(r['status'] for r in rows)),
        final_phases=[r.get('phase') for r in rows],valid_trees=sum(bool(r.get('feasible')) for r in rows),
        solver_reported_zero_gap=sum(bool(r.get('solver_proven_optimal')) for r in rows),reference_matches=sum(bool(r.get('reference_optimal')) for r in rows),
        objectives=values('objective'),wall_seconds=values('wall_seconds'),wall_termination_median_seconds=median('wall_seconds'),
        preprocess_seconds=values('preprocess_seconds'),preprocess_median_seconds=median('preprocess_seconds'),
        api_call_seconds=values('solve_call_seconds',True),api_call_median_seconds=median('solve_call_seconds',True),
        api_allowance_seconds=values('api_time_limit_seconds',True),peak_rss_mb=values('peak_rss_mb'),peak_rss_median_mb=median('peak_rss_mb'),
        reduced=[{k:r.get('instrumentation',{}).get(k) for k in keys} for r in rows],
        dp_entered=values('dp_entered',True),dp_completed=values('dp_completed',True),effective_dp_limit=values('effective_terminal_limit',True),
        bnd_entered=values('rule_entered',True),bnd_completed=values('rule_completed',True),
        bnd_returned_node_certificates=[sum(c.get('returned_node_certificates',0) for c in r.get('instrumentation',{}).get('rule_calls',[])) for r in rows],
        bnd_returned_edge_certificates=[sum(c.get('returned_edge_certificates',0) for c in r.get('instrumentation',{}).get('rule_calls',[])) for r in rows])


def read_workers(run_dir):
    workers={}
    for directory in sorted(run_dir.iterdir()):
        if not directory.is_dir():continue
        output={}
        for name in ('progress.json','instrumentation.json','worker.log'):
            path=directory/name
            if path.exists():output[name]=json.loads(path.read_text()) if path.suffix=='.json' else path.read_text()
        if output:workers[directory.name]=output
    return workers


def sanitize(value,replacements):
    if isinstance(value,dict):return {k:sanitize(v,replacements) for k,v in value.items()}
    if isinstance(value,list):return [sanitize(v,replacements) for v in value]
    if isinstance(value,str):
        for old,new in replacements:value=value.replace(old,new)
    return value


def make_summary(rows,selection):
    arms=list(selection['primary']['constructor_kwargs']);summary=dict(source_commits=selection['primary']['source_commits'],arms={},cases=[],
        sample='Eight targeted cases; independent arms compared only against their contemporaneous current-main baseline.',
        timing='Wall medians are termination times. A speedup ratio requires two validated zero-gap successes in both baseline and arm.',
        proof='Original primal trees/costs independently checked; zero gap is a solver report; reference equality is separate.')
    for case in selection['cases']:
        entry=dict(id=case['id'],arms={})
        for arm in arms:entry['arms'][arm]=metrics([r for r in rows if r['id']==case['id'] and r['label']==arm])
        base=entry['arms']['baseline']
        for arm,m in entry['arms'].items():
            same_objectives=all(a==b for a,b in zip(base['objectives'],m['objectives']))
            m['successful_wall_speedup_vs_baseline']=base['wall_termination_median_seconds']/m['wall_termination_median_seconds'] if arm!='baseline' and base['solver_reported_zero_gap']==2 and m['solver_reported_zero_gap']==2 and same_objectives else None
        summary['cases'].append(entry)
    for arm in arms:
        rr=[r for r in rows if r['label']==arm]
        summary['arms'][arm]=dict(runs=len(rr),valid_trees=sum(bool(r.get('feasible')) for r in rr),
            solver_reported_zero_gap=sum(bool(r.get('solver_proven_optimal')) for r in rr),
            cases_successful_twice=sum(c['arms'][arm]['valid_trees']==2 for c in summary['cases']),
            cases_successful_at_least_once=sum(c['arms'][arm]['valid_trees']>0 for c in summary['cases']),
            statuses=dict(collections.Counter(r['status'] for r in rr)))
    return summary


def render_report(summary,selection,bundle_sha):
    arms=list(summary['arms']);status={'proved_optimal':'P','feasible':'F','no_incumbent':'N','timeout':'T'}
    def outcomes(m):return '+'.join(f'{v}{status.get(k,k)}' for k,v in m['statuses'].items())
    lines=['# Three isolated reduction experiments','',
        'This is a fresh, internally matched local comparison against current main. Each arm uses a separate pinned source commit; the three changes are not stacked. The eight cases are targeted engineering checks, not a random ranking. No historical timing rows are reused.','',
        'P denotes an independently validated original-edge tree with solver-reported zero gap; F a valid unproved incumbent; N explicit internal no-incumbent; T the outer watchdog. Independent validation checks the primal tree and its original cost, not a dual proof. Published-reference equality remains separate.','',
        '| Arm | Successful trees / runs | Zero-gap reports | Cases successful twice / 8 | Source commit |','|---|---:|---:|---:|---|']
    for arm,m in summary['arms'].items():lines.append(f"| {arm} | {m['valid_trees']} / {m['runs']} | {m['solver_reported_zero_gap']} | {m['cases_successful_twice']} / 8 | `{summary['source_commits'][arm]}` |")
    selected={c['id']:c['arms'] for c in summary['cases']}
    dp=selected['track1-052']; bnd=selected['track3-199']; zero=selected['track3-009']
    lines+=['','## Measured interpretation','',
        f"All four arms returned validated zero-gap results on the same six cases in both repetitions. All 48 accepted objectives equal the published optima; none of the experiments completed the two remaining cases within the budget.",'',
        f"- **DP-aware scheduling gives the clearest end-to-end gain here.** On T1/052, median wall time falls from {dp['baseline']['wall_termination_median_seconds']:.3f}s to {dp['dpaware']['wall_termination_median_seconds']:.3f}s ({dp['dpaware']['successful_wall_speedup_vs_baseline']:.2f}×), while the optimum remains 25. Preprocessing falls from {dp['baseline']['preprocess_median_seconds']:.3f}s to {dp['dpaware']['preprocess_median_seconds']:.3f}s; DP handles the larger 62500-edge core. Gains elsewhere are smaller, and T1/066 is slightly slower overall despite less preprocessing.",
        f"- **BND upper-bound reuse removes the T3/199 preprocessing bottleneck.** That phase falls from {bnd['baseline']['preprocess_median_seconds']:.3f}s to {bnd['bndmst']['preprocess_median_seconds']:.3f}s ({bnd['baseline']['preprocess_median_seconds']/bnd['bndmst']['preprocess_median_seconds']:.1f}×), leaving the full 25s API allowance. Both attempts still reach the 30s watchdog without an accepted incumbent, and RSS is higher in these watchdog-limited attempts. Its cheaper bound can weaken reductions: T1/052 retains 23110 edges versus 22949 in baseline, with no speed gain.",
        f"- **Zero-cost contraction activates on T3/009**, shrinking the reduced core from 1796/2744 to 1795/2743 nodes/edges and removing its sole zero edge. Both attempts still end with no incumbent. Observed median RSS falls from {zero['baseline']['peak_rss_median_mb']:.1f} to {zero['zerocost']['peak_rss_median_mb']:.1f}MiB, but this failed-solve, two-repeat result does not establish a general memory or solve-time gain.",'',
        'These are separate-arm results. Small timing differences and unchanged objectives on this sample do not establish an absence of regressions.',
        '','## Whole-worker time and outcome','',
        'Cells show median seconds to termination and the two outcomes. Failed-run medians are not times to solution. Ratios in summary.json are provided only when both baseline and arm return validated zero-gap results twice with matching objectives.','',
        '| Case | '+' | '.join(arms)+' |','|---|'+'---:|'*len(arms)]
    for case in summary['cases']:
        lines.append('| '+case['id']+' | '+' | '.join(f"{case['arms'][a]['wall_termination_median_seconds']:.3f}s; {outcomes(case['arms'][a])}" for a in arms)+' |')
    lines+=['','## Phase, memory and reduced-core details','',
        'Each phase/RSS value is a median where both repetitions completed that measurement. A dash means no complete pair, not zero work. Dimensions and DP counts show both repetitions when they differ. BND counters record returned certificates from completed calls; they are not automatically distinct applied deletions.','',
        '| Case / arm | Preprocess s | API call s | Peak MiB | Reduced n/m/t/zero edges | DP calls |','|---|---:|---:|---:|---|---|']
    def number(x):return '—' if x is None else f'{x:.3f}'
    for case in summary['cases']:
        for arm,m in case['arms'].items():
            dimensions=['/'.join(str(d[k]) if d[k] is not None else '?' for k in ('reduced_nodes','reduced_edges','reduced_terminals','reduced_zero_edges')) for d in m['reduced']]
            dimensions=list(dict.fromkeys(dimensions))
            lines.append(f"| {case['id']} / {arm} | {number(m['preprocess_median_seconds'])} | {number(m['api_call_median_seconds'])} | {m['peak_rss_median_mb']:.2f} | {'; '.join(dimensions)} | {m['dp_entered']} |")
    lines+=['','## Protocol and artifacts','',
        'Two serial repetitions reverse the four-arm order. Every worker is fresh, with a 25s API solve cap subject to remaining pipeline allowance, 30s outer wall watchdog, 4GiB sampled RSS guard and 50ms polling; final ru_maxrss is retained where available. Solver, BLAS, reduction and ascent workers are one, hash/random seed 0. DP/uninterruptible work still relies on the outer watchdog. Preprocessing is enabled; dual ascent and decomposition are disabled. The production DP ceiling remains 11.','',
        'Every row records source identities and shared dependency versions. The NetworkX wheel and all four source commits are pinned; the other installed dependencies are shared and recorded. NetworkX 3.6.1 comes from the same isolated locked wheel in all arms. BND observation wrappers and reduced-zero-edge counting are matched across this matrix, but differ from the earlier 32-row protocol. Treat historical timings descriptively only.','',
        'Constructor arguments are recorded in selection.json. The dpaware arm enables dp_aware=True; zerocost enables contract_zero_cost=True; baseline and bndmst use their source defaults. Returned original trees are checked by the independent standard-library GR parser and union-find validator in audit.py. Source files and archive manifests are verified against every declared git commit.','',
        f'`results.json.gz` SHA256: `{bundle_sha}`. It contains all 64 rows, raw worker outputs, complete accepted edge certificates and source/dependency provenance. `summary.json` retains per-repeat outcomes, phases, resource metrics, reduced hashes/fixed costs and instrumentation; `audit.json` records independent checks. No failed attempt is repaired or assigned an invented incumbent.','',
        'Reproduce with the pinned NetworkX wheel, a repository containing all four commits, and the selected official PACE GR files/reference CSVs (see selection.json):','',
        '```sh','python3 reproduce.py --repository REPO --wheel networkx-3.6.1-py3-none-any.whl --inputs DATA --output RUN',
        'python3 audit.py --results RUN/final/results.json --selection selection.json --driver measure.py --sources RUN/sources.json --input-map RUN/input-map.json --reference-dir DATA --repository REPO --overlay-manifest RUN/overlay-manifest.json --output RUN/audit.json','```','',
        'Separate correctness checks: recorded branch full suites passed 4194 (DP-aware), 4183 (BND), and 4206 (zero-cost) tests, with 26 skips each. The combined checkout passed 4247 tests with 26 skips in both ordinary and single-worker environments. Four additional combined interaction checks passed in 0.75s at commit 981207f8fa2dd6ae035d561b555aea1bc5625c80; its production tree equals the later full-suite commit 8211c370a58dd04ed0d4dfd18a27da7e8122f6ea. The test script and combined-interaction-result.json retain the command/source identity and reported completion excerpt; no separate full log was saved for those four checks. test-log-index.json records full-suite log hashes and retained tails. These compatibility checks are separate from the 64 observations.', '',
        'The sample does not establish benefits for arbitrary instances, prize-collecting variants or Snellius. Source changes remain separate experiments; these results alone are not a merge decision.']
    return '\n'.join(lines)+'\n'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,default=HERE/'final');p.add_argument('--output',type=Path,default=HERE/'report')
    p.add_argument('--sources',type=Path,default=HERE/'sources/sources.json');p.add_argument('--input-map',type=Path,default=HERE/'local-inputs.json')
    p.add_argument('--selection',type=Path,default=HERE/'selection.json');p.add_argument('--driver',type=Path,default=HERE/'measure.py')
    for k in ('reference-dir','repository','overlay-manifest'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();rows=json.loads((a.run_dir/'results.json').read_text());selection=json.loads(a.selection.read_text())
    source_paths=json.loads(a.sources.read_text());input_paths=json.loads(a.input_map.read_text())
    checked=audit.audit_rows(rows,a.selection,a.driver,source_paths,input_paths,a.reference_dir,a.repository,a.overlay_manifest)
    replacements=[(str(Path(path).resolve()),f'<{arm}-source>') for arm,path in source_paths.items()]
    cases={c['id']:c for c in selection['cases']}
    replacements += [(str(Path(path).resolve()),f"Track{cases[c]['track']}/{cases[c]['instance']}") for c,path in input_paths.items()]
    replacements += [(str(a.run_dir.resolve()),'<run-directory>'),(str(HERE.resolve()),'<experiment-directory>')]
    replacements += [(f'/private/tmp/{name}',f'<{label}-test-checkout>') for name,label in (
        ('steinerpy-dp-aware','dpaware'),('steinerpy-bnd-mst','bndmst'),
        ('steinerpy-zero-cost','zerocost'),('steinerpy-reduction-combined','combined'))]
    replacements.sort(key=lambda x:len(x[0]),reverse=True)
    bundle=sanitize(dict(rows=rows,selection=selection,environment=json.loads((a.run_dir/'environment.json').read_text()),
        raw_worker_outputs=read_workers(a.run_dir),overlay_manifest=json.loads(a.overlay_manifest.read_text()),
        source_snapshots={arm:json.loads((Path(path)/'SNAPSHOT.json').read_text()) for arm,path in source_paths.items()}),replacements)
    a.output.mkdir(parents=True,exist_ok=True)
    with (a.output/'results.json.gz').open('wb') as out:
        with gzip.GzipFile(fileobj=out,mode='wb',mtime=0) as zipped:zipped.write((json.dumps(bundle,indent=2,allow_nan=False)+'\n').encode())
    digest=audit.sha(a.output/'results.json.gz');summary=make_summary(rows,selection);summary['results_sha256']=digest
    for name,value in [('summary.json',summary),('audit.json',checked)]: (a.output/name).write_text(json.dumps(value,indent=2)+'\n')
    for source,name in [(a.driver,'measure.py'),(a.selection,'selection.json'),(HERE/'audit.py','audit.py'),(HERE/'package.py','package.py'),(HERE/'reproduce.py','reproduce.py'),(HERE/'prepare.py','prepare.py'),(HERE/'PROTOCOL.md','PROTOCOL.md'),(HERE/'test_combined_reductions.py','test_combined_reductions.py'),(HERE/'combined-interaction-result.json','combined-interaction-result.json')]:shutil.copyfile(source,a.output/name)
    (a.output/'README.md').write_text(render_report(summary,selection,digest))
    tests={}
    for path in sorted(list(HERE.glob('*-full-tests.log'))+list(HERE.glob('*-full-tests-single-thread.log'))):
        text=path.read_text();tests[path.name]=dict(raw_sha256=audit.sha(path),tail=sanitize('\n'.join(text.splitlines()[-12:]),replacements))
    tests['combined-interaction-result.json']=json.loads((HERE/'combined-interaction-result.json').read_text())
    (a.output/'test-log-index.json').write_text(json.dumps(tests,indent=2)+'\n')
    print(json.dumps(dict(output=str(a.output),results_sha256=digest,audit_status=checked['status'],accepted_trees=checked['accepted_original_trees'],arms=summary['arms']),indent=2))

if __name__=='__main__':main()
