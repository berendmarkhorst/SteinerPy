"""Summarize only accepted certificates; preserve timeout observations separately."""
import collections, json, statistics
from pathlib import Path
ROOT = Path(__file__).resolve().parent
for stage in ('long-edge', 'dp-pilot', 'dp-default'):
    path = ROOT/stage/'results.json'
    if not path.exists():
        continue
    rows = json.loads(path.read_text())
    grouped = collections.defaultdict(list)
    for row in rows:
        grouped[(row['id'], row['label'])].append(row)
    summary = []
    for (case, label), observations in grouped.items():
        accepted = [r for r in observations if r.get('feasible')]
        entry = dict(case=case, label=label, observations=len(observations),
            valid=len(accepted), proved=sum(bool(r.get('solver_proven_optimal')) for r in accepted),
            status_counts=dict(collections.Counter(r['status'] for r in observations)),
            median_wall_seconds=statistics.median(r['wall_seconds'] for r in observations),
            max_peak_rss_mb=max(r['peak_rss_mb'] for r in observations),
            objectives=sorted(set(r['objective'] for r in accepted)),
            reduced_terminals=sorted(set(r.get('instrumentation',{}).get('reduced_terminals') for r in observations)),
            dp_executed=sum(r.get('instrumentation',{}).get('dp_executed',False) for r in observations))
        for field in ('preprocess_seconds','solve_seconds'):
            values=[r[field] for r in observations if field in r]
            if values: entry['median_'+field]=statistics.median(values)
        summary.append(entry)
    (ROOT/stage/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(stage, len(rows), 'observations')
    for entry in summary:
        print(json.dumps(entry))
