import json
import os
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np

root = Path(os.environ['GTN_RUN'])
cfg = json.loads((root/'config_frozen.json').read_text())
base = root/cfg['out_dir']
prep = base/'prepared'
meta = json.loads((prep/'labels.json').read_text())
years = np.asarray(meta['years'])
codes = np.asarray([str(c).zfill(6) for c in meta['products']])
n = len(meta['nodes'])
assert years.tolist() == list(range(1995,2025)) and n == 234
assert len(set(codes)) == 5018 and cfg['self_trade'] == 'keep'

def finish(name):
    target = Path(name)
    with ZipFile(target.with_suffix('.tmp'),'w',ZIP_DEFLATED) as archive:
        for p in sorted(Path.cwd().iterdir()):
            if p.suffix in ('.pdf','.gz','.csv'):
                archive.write(p,p.name)
    target.with_suffix('.tmp').replace(target)
    print('RESULT:',target.resolve(),flush=True)
