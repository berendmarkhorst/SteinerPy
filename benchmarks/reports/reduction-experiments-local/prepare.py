"""Archive the four frozen source commits and install the pinned local wheel."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile
import zipfile

HERE = Path(__file__).resolve().parent
p = argparse.ArgumentParser(description=__doc__)
for name in ('repository', 'wheel', 'output'):
    p.add_argument('--' + name, type=Path, required=True)
a = p.parse_args()
a.output = a.output.resolve()
a.output.mkdir(parents=True, exist_ok=True)
selection = json.loads((HERE/'selection.json').read_text())
sha = lambda data: hashlib.sha256(data).hexdigest()
sources = {}
for label, commit in selection['primary']['source_commits'].items():
    root = a.output/label
    root.mkdir(exist_ok=True)
    data = subprocess.check_output(['git', '-C', str(a.repository), 'archive',
        commit, 'steinerpy', 'benchmarks/pace2018.py', 'benchmarks/stp_parser.py', 'pyproject.toml'])
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        archive.extractall(root, filter='data')
    files = {str(f.relative_to(root)): sha(f.read_bytes())
        for f in sorted(root.rglob('*')) if f.is_file() and f.name != 'SNAPSHOT.json'}
    (root/'SNAPSHOT.json').write_text(json.dumps(dict(commit=commit,
        files_sha256=files, archive_sha256=sha(data)), indent=2)+'\n')
    sources[label] = str(root)
(a.output/'sources.json').write_text(json.dumps(sources, indent=2)+'\n')
assert sha(a.wheel.read_bytes()) == 'd47fbf302e7d9cbbb9e2555a0d267983d2aa476bac30e90dfbe5669bd57f3762'
with zipfile.ZipFile(a.wheel) as archive:
    archive.extractall(a.output/'overlay')
files = {str(f.relative_to(a.output/'overlay')): sha(f.read_bytes())
    for f in sorted((a.output/'overlay/networkx').rglob('*.py'))}
(a.output/'overlay-manifest.json').write_text(json.dumps(dict(package='networkx',
    version='3.6.1', wheel_sha256=sha(a.wheel.read_bytes()), files_sha256=files), indent=2)+'\n')
print('Prepared four frozen source archives and shared NetworkX3.6.1 overlay.')
