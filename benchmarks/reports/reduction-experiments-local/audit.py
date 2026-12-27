"""Independent, standard-library audit of the frozen four-arm experiment.

No solver, SteinerPy parser, or NetworkX functions are imported. Original GR
costs and terminals are checked directly; union-find validates every tree.
"""
import argparse
import collections
import csv
from decimal import Decimal
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess
import tarfile

SCORED = ('objective', 'gap', 'reported_lower_bound', 'solution_edges',
          'solution_nodes', 'reference_ratio', 'reference_optimal', 'solver_proven_optimal')
THREAD_ENV = dict.fromkeys(('STEINERPY_THREADS', 'STEINERPY_REDUCE_JOBS',
    'STEINERPY_ASCENT_JOBS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
    'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'), '1')
THREAD_ENV.update(PYTHONDONTWRITEBYTECODE='1', PYTHONHASHSEED='0')
ARCHIVE_PATHS = ('steinerpy', 'benchmarks/pace2018.py', 'benchmarks/stp_parser.py', 'pyproject.toml')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(a, b):
    return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-6)


def parse_gr(text):
    """Read the selected simple undirected PACE GR format, retaining exact costs."""
    section = None
    n = expected_edges = expected_terminals = None
    edges = {}
    terminals = []
    for number, line in enumerate(text.splitlines(), 1):
        parts = line.strip().split()
        if not parts or parts[0].startswith('#'):
            continue
        tag = parts[0].lower()
        if tag == 'section':
            section = parts[1].lower()
        elif tag in ('end', 'eof'):
            section = None
        elif section == 'graph' and tag == 'nodes':
            n = int(parts[1])
        elif section == 'graph' and tag == 'edges':
            expected_edges = int(parts[1])
        elif section == 'graph' and tag == 'e':
            require(len(parts) == 4, f'Invalid edge at line {number}')
            u, v = map(int, parts[1:3]); cost = Decimal(parts[3])
            key = tuple(sorted((u, v)))
            require(u != v and key not in edges, 'Input must be a simple undirected graph')
            require(cost.is_finite() and cost >= 0, 'Invalid original edge cost')
            edges[key] = cost
        elif section == 'terminals' and tag == 'terminals':
            expected_terminals = int(parts[1])
        elif section == 'terminals' and tag == 't':
            terminals.append(int(parts[1]))
    require(isinstance(n, int) and n > 0, 'Missing original vertex count')
    require(len(edges) == expected_edges, 'Original edge count mismatch')
    require(len(terminals) == expected_terminals and len(set(terminals)) == len(terminals),
            'Original terminal count or uniqueness mismatch')
    require(all(1 <= u <= n for e in edges for u in e), 'Original edge endpoint outside declared range')
    require(all(1 <= t <= n for t in terminals), 'Original terminal outside declared range')
    return dict(nodes=n, edges=edges, terminals=terminals)


def validate_certificate(graph, row, case):
    parents = {}
    ranks = {}
    def find(v):
        if v not in parents:
            parents[v] = v; ranks[v] = 0
        while parents[v] != v:
            parents[v] = parents[parents[v]]; v = parents[v]
        return v
    def union(a, b):
        a, b = find(a), find(b)
        require(a != b, 'Selected edges contain a cycle')
        if ranks[a] < ranks[b]: a, b = b, a
        parents[b] = a
        if ranks[a] == ranks[b]: ranks[a] += 1
    for t in graph['terminals']: find(t)
    selected = set(); cost = Decimal(0)
    for edge in row['solution_edges']:
        require(isinstance(edge, list) and len(edge) == 2, 'Malformed selected edge')
        require(all(isinstance(v, int) and not isinstance(v, bool) for v in edge), 'Noninteger original ID')
        u, v = edge; key = tuple(sorted(edge))
        require(key in graph['edges'] and key not in selected, 'Unknown or duplicate original edge')
        selected.add(key); cost += graph['edges'][key]; union(u, v)
    require(parents and len({find(v) for v in parents}) == 1, 'Selected edges do not connect all terminals')
    require(len(selected) == len(parents)-1, 'Selected edge count is not a tree')
    if 'solution_nodes' in row:
        require(len(row['solution_nodes']) == len(set(row['solution_nodes'])) and set(row['solution_nodes']) == set(parents), 'Selected vertex certificate differs from tree vertices')
    objective = row['objective']
    require(isinstance(objective, (int, float)) and not isinstance(objective, bool) and math.isfinite(objective), 'Invalid objective')
    require(close(cost, objective), 'Original-edge cost differs from reported objective')
    require(objective >= case['reference_lower']-1e-6, 'Objective below published lower bound')
    gap = row.get('gap')
    require(gap is None or (isinstance(gap, (int, float)) and math.isfinite(gap) and gap >= 0), 'Invalid gap')
    bound = None if gap is None else objective-gap*max(1.0, abs(objective))
    if bound is None:
        require(row.get('reported_lower_bound') is None, 'Unknown gap acquired an invented lower bound')
    else:
        require(bound <= case['reference_upper']+1e-6 and bound <= objective+1e-6, 'Reported lower bound contradicts a feasible upper')
        require(close(bound, row['reported_lower_bound']), 'Stored lower bound does not reconstruct from gap')
    proof = gap == 0
    reference = case['reference_lower'] == case['reference_upper'] and abs(objective-case['reference_upper']) <= 1e-6
    require(row['solver_proven_optimal'] == proof, 'Solver zero-gap flag mismatch')
    require(row['reference_optimal'] == reference, 'Published-reference equality flag mismatch')
    require(row['status'] == ('proved_optimal' if proof else 'feasible'), 'Accepted status differs from gap semantics')
    require(close(row['reference_ratio'], case['reference_upper']/objective if objective else 1), 'Reference ratio mismatch')
    return dict(original_vertices=len(parents), original_edges=len(selected), exact_original_cost=str(cost),
                solver_reported_zero_gap=proof, reference_match=reference)


def source_identity(root, expected_commit, repository):
    root = Path(root); snapshot_path = root/'SNAPSHOT.json'
    manifest = json.loads(snapshot_path.read_text())
    require(manifest['commit'] == expected_commit, 'Snapshot does not have the declared arm commit')
    for name, digest in manifest['files_sha256'].items():
        require(sha(root/name) == digest, f'Mutated snapshot file: {name}')
    archive = subprocess.check_output(['git', '-C', str(repository), 'archive', expected_commit, *ARCHIVE_PATHS])
    require(hashlib.sha256(archive).hexdigest() == manifest['archive_sha256'], 'Snapshot archive does not match the pinned git commit')
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        git_files = {m.name: hashlib.sha256(tar.extractfile(m).read()).hexdigest() for m in tar.getmembers() if m.isfile()}
    require(git_files == manifest['files_sha256'], 'Snapshot file manifest differs from the exact git archive')
    files = {str(p.relative_to(root)): sha(p) for p in sorted((root/'steinerpy').rglob('*.py'))}
    for name in ('benchmarks/pace2018.py', 'benchmarks/stp_parser.py'): files[name] = sha(root/name)
    require(all(manifest['files_sha256'].get(k) == v for k,v in files.items()), 'Unexpected imported source file')
    return dict(commit=expected_commit, files_sha256=files, archive_sha256=manifest['archive_sha256'],
        snapshot_manifest_sha256=sha(snapshot_path), tree_sha256=hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest())


def audit_rows(rows, selection_path, driver_path, source_paths, input_paths, reference_dir, repository, overlay_manifest_path):
    selection_path = Path(selection_path); selection = json.loads(selection_path.read_text()); config = selection['primary']
    cases = {c['id']: c for c in selection['cases']}; arms = list(config['constructor_kwargs'])
    require(len(cases) == len(selection['cases']) and list(cases) == config['cases'], 'Declared case order/uniqueness mismatch')
    require(set(config['source_commits']) == set(arms) == set(source_paths), 'Source arms are not all explicitly pinned')
    expected = [(c, arm, rep) for c in config['cases'] for rep,order in enumerate(config['revision_order'], 1) for arm in order]
    actual = [(r['id'], r['label'], r['repeat']) for r in rows]
    require(len(expected) == config['planned_observations'] == 64 and actual == expected and len(set(actual)) == 64, 'Expected exactly64 unique rows in the frozen serial order')
    sources = {arm: source_identity(source_paths[arm], config['source_commits'][arm], repository) for arm in arms}
    source_digest = hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()
    overlay = json.loads(Path(overlay_manifest_path).read_text())
    require(overlay['version'] == '3.6.1' and overlay['wheel_sha256'] == 'd47fbf302e7d9cbbb9e2555a0d267983d2aa476bac30e90dfbe5669bd57f3762', 'Unexpected NetworkX overlay')
    for name,digest in selection['manifest_sha256'].items(): require(sha(Path(reference_dir)/name) == digest, 'Official reference manifest hash differs')
    graphs = {}
    for case_id,case in cases.items():
        path = Path(input_paths[case_id]); require(sha(path) == case['sha256'], 'Original input hash differs')
        graph = parse_gr(path.read_text()); graphs[case_id] = graph
        require((graph['nodes'],len(graph['edges']),len(graph['terminals'])) == (case['nodes'],case['edges'],case['terminals']), 'Parsed original dimensions differ')
        with (Path(reference_dir)/f"track{case['track']}.csv").open() as stream:
            ref = next(x for x in csv.DictReader(stream) if x['paceName'].strip() == case['instance'])
        require((float(ref.get('opt',ref.get('lower'))),float(ref.get('opt',ref.get('upper')))) == (case['reference_lower'],case['reference_upper']), 'Published reference bounds differ')
    runtime_keys = ('python', 'platform', 'packages', 'thread_environment_common')
    shared_runtime = {key: rows[0]['run_identity'][key] for key in runtime_keys}
    certificates = []; failures = collections.Counter()
    for row in rows:
        case = cases[row['id']]; identity = row['run_identity']; arm = row['label']
        require(all(identity[key] == shared_runtime[key] for key in runtime_keys), 'Runtime dependency/platform identity differs between observations')
        require(identity['source'] == sources[arm], 'Row source identity differs from checked snapshot')
        require(identity['source_manifest_sha256'] == source_digest, 'Combined source manifest hash differs')
        require(identity['driver_sha256'] == sha(driver_path) and identity['selection_sha256'] == sha(selection_path), 'Frozen driver/selection hash differs')
        require(identity['networkx_overlay_manifest_sha256'] == sha(overlay_manifest_path) and identity['networkx_wheel_sha256'] == overlay['wheel_sha256'], 'Row dependency provenance differs')
        require(identity['constructor_kwargs'] == config['constructor_kwargs'][arm], 'Constructor options differ from declared arm')
        require(identity['thread_environment'] == THREAD_ENV, 'Thread/worker/seed environment differs')
        require((identity['time_limit'],identity['api_solve_cap_seconds'],identity['rss_gib']) == (30,25,4), 'Resource-budget identity differs')
        require(identity['preprocess'] is True and identity['dual_ascent'] is False and identity['decompose'] is False, 'Solver route identity differs')
        require(identity['input_sha256'] == row['instance_sha256'] == case['sha256'], 'Row input identity differs')
        require(all(row[k] == case[k] for k in ('track','instance','reference_lower','reference_upper')), 'Row reference/case fields differ')
        require(row['stage'] == identity['stage'] == 'exact', 'Unexpected run stage')
        require(math.isfinite(row['wall_seconds']) and row['wall_seconds'] >= 0 and math.isfinite(row['peak_rss_mb']) and row['peak_rss_mb'] >= 0, 'Invalid resource measurement')
        stats = row.get('instrumentation', {})
        if stats or row.get('feasible'):
            require(stats.get('effective_terminal_limit') == 11 and stats.get('dp_environment') is None, 'Unexpected DP dispatch environment')
        if 'networkx_version' in stats or row.get('feasible') or stats.get('constructor_entered'):
            require(stats.get('networkx_version') == '3.6.1', 'Worker did not confirm the pinned dependency')
        if not stats:
            require(not row.get('feasible') and row.get('phase') in ('startup', 'imports'), 'Missing instrumentation after imports')
        if 'api_time_limit_seconds' in stats: require(0 <= stats['api_time_limit_seconds'] <= 25, 'API budget exceeded its cap')
        if row.get('feasible'):
            certificate = validate_certificate(graphs[row['id']], row, case)
            certificates.append(dict(id=row['id'], arm=arm, repeat=row['repeat'], **certificate))
        else:
            require(not any(k in row for k in SCORED), 'Unaccepted row retains scored fields')
            require(row['status'] not in ('proved_optimal','feasible'), 'Unaccepted row has a success status')
            failures[row['status']] += 1
    return dict(status='passed', observations=len(rows), source_commits=config['source_commits'], runtime=shared_runtime,
        accepted_original_trees=len(certificates), solver_reported_zero_gap=sum(c['solver_reported_zero_gap'] for c in certificates),
        published_reference_matches=sum(c['reference_match'] for c in certificates), unaccepted_statuses=dict(failures),
        proof_scope='Independent primal tree/cost validation; zero gap is a solver report, not an independently checked dual proof.',
        source_check='All source files and archive hashes checked against the exact declared git commits.', certificates=certificates)


def self_check():
    text='SECTION Graph\nNodes 3\nEdges 3\nE 1 2 0\nE 2 3 2\nE 1 3 5\nEND\nSECTION Terminals\nTerminals 2\nT 1\nT 3\nEND\nEOF\n'
    graph=parse_gr(text);case=dict(reference_lower=2,reference_upper=2)
    row=dict(solution_edges=[[1,2],[2,3]],solution_nodes=[1,2,3],objective=2,gap=0,reported_lower_bound=2,
             solver_proven_optimal=True,reference_optimal=True,reference_ratio=1,status='proved_optimal')
    require(validate_certificate(graph,row,case)['exact_original_cost']=='2','Valid zero-cost tree failed')
    unknown=dict(row,gap=None,reported_lower_bound=None,solver_proven_optimal=False,status='feasible')
    require(not validate_certificate(graph,unknown,case)['solver_reported_zero_gap'],'Unknown gap became proof')
    for change in (dict(solution_edges=[[1,2]]),dict(solution_edges=[[1,2],[2,1]]),dict(solution_edges=[[1,2],[2,3],[1,3]]),dict(solution_edges=[[1,4],[4,3]]),dict(objective=3),dict(gap=-1),dict(solver_proven_optimal=False)):
        try:validate_certificate(graph,dict(row,**change),case)
        except (ValueError, KeyError):pass
        else:raise ValueError('Invalid certificate accepted in self-check')
    print('Independent parser/union-find/cost/gap checks passed; no solver imports.')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--self-check',action='store_true')
    for k in ('results','selection','driver','sources','input-map','reference-dir','repository','overlay-manifest','output'):p.add_argument('--'+k,type=Path)
    a=p.parse_args()
    if a.self_check:return self_check()
    required=('results','selection','driver','sources','input_map','reference_dir','repository','overlay_manifest')
    require(all(getattr(a,k) is not None for k in required),'All audit input arguments are required')
    payload=json.loads(gzip.decompress(a.results.read_bytes()) if a.results.suffix=='.gz' else a.results.read_text())
    rows=payload['rows'] if isinstance(payload,dict) else payload
    result=audit_rows(rows,a.selection,a.driver,json.loads(a.sources.read_text()),json.loads(a.input_map.read_text()),a.reference_dir,a.repository,a.overlay_manifest)
    if a.output:a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='certificates'},indent=2))

if __name__=='__main__':main()
