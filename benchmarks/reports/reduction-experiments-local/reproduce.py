"""Prepare the pinned sources/dependency and rerun the serial four-arm matrix.

Requires the shared numerical dependencies listed in results.json.gz and a
repository containing all four declared commits. No global installation occurs.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('repository', 'wheel', 'inputs', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    args.output = args.output.resolve()
    selection = json.loads((HERE/'selection.json').read_text())
    input_paths = {}
    for case in selection['cases']:
        path = (args.inputs/f"Track{case['track']}"/case['instance']).resolve()
        if hashlib.sha256(path.read_bytes()).hexdigest() != case['sha256']:
            raise ValueError(f"Input checksum differs: {case['id']}")
        input_paths[case['id']] = str(path)
    for name, digest in selection['manifest_sha256'].items():
        if hashlib.sha256((args.inputs/name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Reference checksum differs: {name}')
    subprocess.run([sys.executable, str(HERE/'prepare.py'), '--repository',
        str(args.repository.resolve()), '--wheel', str(args.wheel.resolve()),
        '--output', str(args.output)], check=True)
    (args.output/'input-map.json').write_text(json.dumps(input_paths, indent=2)+'\n')
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE='1',
                       PYTHONPATH=str(args.output/'overlay'))
    subprocess.run([sys.executable, str(HERE/'measure.py'),
        '--selection', str(HERE/'selection.json'),
        '--sources', str(args.output/'sources.json'),
        '--input-map', str(args.output/'input-map.json'),
        '--reference-dir', str(args.inputs.resolve()),
        '--networkx-overlay', str(args.output/'overlay'),
        '--output', str(args.output/'final')], env=environment, check=True)


if __name__ == '__main__':
    main()
