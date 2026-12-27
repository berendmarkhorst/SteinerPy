"""Derive DP evidence tables without treating reference matches as solver proofs."""
import collections
import json
from pathlib import Path
import statistics

ROOT=Path(__file__).resolve().parent
rows=json.loads((ROOT/'dp-default/results.json').read_text())

def group(row):
    if row['prior_known']:return 'prior_known_11'
    if row['instrumentation']['reduced_terminals']==11:return 'new_11'
    return 'control_'+str(row['instrumentation']['reduced_terminals'])

summary=[]
for cohort in ('new_11','prior_known_11','control_10','control_12'):
    for label in ('baseline','default11'):
        part=[r for r in rows if group(r)==cohort and r['label']==label]
        if not part:continue
        accepted=[r for r in part if r.get('feasible')]
        summary.append(dict(cohort=cohort,label=label,cases=len({r['id'] for r in part}),observations=len(part),
            accepted_certificates=len(accepted),reference_optimal=sum(bool(r.get('reference_optimal')) for r in accepted),
            solver_proven_optimal=sum(bool(r.get('solver_proven_optimal')) for r in accepted),
            status_counts=dict(collections.Counter(r['status'] for r in part)),
            failures=[dict(case=r['id'],repeat=r['repeat'],status=r['status'],phase=r.get('phase'),error=r.get('error')) for r in part if not r.get('feasible')]))
(ROOT/'dp-default/cohort-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
lines=[]
for cohort,title in (('new_11','Newly screened eleven-terminal cores'),('prior_known_11','Prior-known motivating eleven-terminal core'),('control_10','Unchanged ten-terminal controls'),('control_12','Unchanged twelve-terminal controls')):
    lines.extend(['### '+title,'','| Instance | Reduced nodes | Baseline wall (s) | Default11 wall (s) | Baseline RSS (MiB) | Default11 RSS (MiB) | Accepted certificates | Reference optimum |','|---|---:|---:|---:|---:|---:|---|---:|'])
    ids=sorted({r['id'] for r in rows if group(r)==cohort})
    for case in ids:
        parts={label:[r for r in rows if r['id']==case and r['label']==label] for label in ('baseline','default11')}
        if not all(parts.values()):continue
        first=parts['baseline'][0]
        wall=[statistics.median(r['wall_seconds'] for r in parts[label]) for label in ('baseline','default11')]
        rss=[statistics.median(r['peak_rss_mb'] for r in parts[label]) for label in ('baseline','default11')]
        accepted=[sum(bool(r.get('feasible')) for r in parts[label]) for label in ('baseline','default11')]
        name=case.replace('track','T').replace('-','/')
        lines.append(f"| {name} | {first['instrumentation']['reduced_nodes']} | {wall[0]:.3f} | {wall[1]:.3f} | {rss[0]:.1f} | {rss[1]:.1f} | {accepted[0]}/2 → {accepted[1]}/2 | {first['reference_upper']:,.0f} |")
    lines.append('')
(ROOT/'dp-default/tables.md').write_text('\n'.join(lines)+'\n')
print(json.dumps(summary,indent=2))
