from __future__ import annotations
import argparse
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path
from .util import ROOT, load_config, log, atomic_json, versions, stage_lock, n_jobs


def check(cfg):
    modules=['numpy','pandas','scipy','sklearn','numba','joblib','threadpoolctl',
             'pyarrow','igraph','leidenalg','matplotlib','networkx','jinja2']
    missing=[]
    for name in modules:
        try: importlib.import_module(name)
        except Exception as exc: missing.append(f'{name}: {exc}')
    log(f'Python executable: {sys.executable}')
    log(json.dumps(versions(),indent=2))
    if missing:
        raise RuntimeError('Environment check failed:\n'+'\n'.join(missing)+
            '\nDo not install into the shared base. Install requirements.txt in .venv and resubmit.')
    from .data import universe,iter_batches
    from .communities import leiden_benchmark,spectral
    import numpy as np
    universe(cfg)
    if not Path(cfg['data_path']).exists(): raise FileNotFoundError(cfg['data_path'])
    # Same code as production: one Arrow batch only, not a full 30-year load.
    batch=next(iter_batches(cfg['data_path']))
    log(f'Real input read check: {len(batch["v"]):,} rows; fields {list(batch)}')
    if not np.isfinite(batch['v']).all(): raise ValueError('Nonfinite sample values.')
    # Verify compiled extensions, including Leiden, before expensive computation.
    s=np.array([[1,.9,.1,.2],[.9,1,.15,.1],[.1,.15,1,.85],[.2,.1,.85,1]])
    spectral(s,2); leiden_benchmark(s,k_nn=2,resolutions=(.5,1),seed=0)
    subprocess.run([sys.executable,'-m','unittest','discover','-s',str(ROOT/'tests'),'-p','test_core.py'],check=True,cwd=ROOT)
    result={'versions':versions(),'python_executable':sys.executable,'sample_rows_read':len(batch['v']),
            'job_id':os.environ.get('SLURM_JOB_ID'),'passed':True}
    atomic_json(Path(cfg['out_dir'])/'environment_check.json',result)
    log('Environment, real input sample, and numerical checks passed.')


def main(argv=None):
    p=argparse.ArgumentParser(description='GTN final rerun; no data paths required on the command line.')
    p.add_argument('stage',choices=['check','prepare','temporal','communities','influence-product','influence-chapter','fitness','figures'])
    p.add_argument('--config',type=Path,default=ROOT/'config.json')
    args=p.parse_args(argv); cfg=load_config(args.config)
    log(f'Stage {args.stage}; allocated workers={n_jobs()}; output={cfg["out_dir"]}')
    with stage_lock(cfg['out_dir'],args.stage):
        if args.stage=='check': check(cfg); return
        if args.stage=='prepare':
            from .data import prepare
            prepare(cfg); return
        if not (Path(cfg['out_dir'])/'prepared'/'COMPLETE').exists():
            raise RuntimeError('Preparation must complete before this stage.')
        if args.stage.startswith('influence-'):
            from .influence import run
            run(cfg,args.stage.split('-')[1])
        else:
            module={'figures':'plots'}.get(args.stage,args.stage)
            importlib.import_module('gtn.'+module).run(cfg)

if __name__=='__main__': main()
