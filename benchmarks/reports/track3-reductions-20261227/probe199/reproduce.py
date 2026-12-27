"""Relocate only the three scratch paths in the preserved, executed probe source."""
import argparse,subprocess,sys
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
for k in ('baseline','input','output'):p.add_argument('--'+k,type=Path,required=True)
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
s=Path(__file__).with_name('executed.py').read_text()
for old,new in {
 '/private/tmp/steinerpy-track3-reduction-evaluation/probe199':a.output.resolve(),
 '/private/tmp/steinerpy-postmerge-baseline':a.baseline.resolve(),
 '/private/tmp/steinerpy-pace-inputs/Track3/instance199.gr':a.input.resolve(),
}.items():s=s.replace(repr(old),repr(str(new)))
script=a.output/'relocated-driver.py';script.write_text(s)
subprocess.run([sys.executable,str(script)],check=True)
