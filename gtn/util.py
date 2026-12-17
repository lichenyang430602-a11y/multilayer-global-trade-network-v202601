"""Small I/O and provenance helpers. Plotting never changes compute identities."""
from __future__ import annotations
import contextlib
import fcntl
import hashlib
import json
import os
import platform
import time
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def log(message):
    print(time.strftime('[%Y-%m-%d %H:%M:%S] ') + str(message), flush=True)


def load_config(path=None):
    path = Path(path or ROOT / 'config.json').resolve()
    cfg = json.loads(path.read_text())
    for key in ('data_path', 'out_dir', 'economy_codes', 'product_codes', 'country_metadata'):
        p = Path(cfg[key]).expanduser()
        cfg[key] = str(p if p.is_absolute() else path.parent / p)
    cfg['years'] = list(range(int(cfg['start_year']), int(cfg['end_year']) + 1))
    if len(cfg['years']) < 2 or cfg['self_trade'] not in ('keep', 'drop'):
        raise ValueError('Need >=2 years and self_trade=keep or drop.')
    return cfg


def n_jobs():
    return max(1, int(os.environ.get('GTN_N_JOBS') or os.environ.get('SLURM_CPUS_PER_TASK') or '1'))


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def atomic_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    os.replace(tmp, path)


def atomic_npz(path, **arrays):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('wb') as f:
        np.savez(f, **arrays)
    os.replace(tmp, path)


def atomic_npy(path, array):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('wb') as f:
        np.save(f, array, allow_pickle=False)
    os.replace(tmp, path)


def versions():
    result = {'python': platform.python_version()}
    for name in ('numpy','pandas','scipy','scikit-learn','numba','joblib','threadpoolctl',
                 'pyarrow','igraph','leidenalg','matplotlib','networkx'):
        try: result[name] = version(name)
        except PackageNotFoundError: result[name] = None
    return result


def stage_identity(cfg, stage, sources, settings):
    data = json.loads((Path(cfg['out_dir']) / 'prepared' / 'manifest.json').read_text())
    if data['settings'] != data_settings(cfg):
        raise ValueError('Prepared data and config differ. Use a new out_dir / prepare again.')
    return {'stage': stage, 'prepared_id': data['id'], 'settings': settings,
            'sources': {s: file_hash(Path(__file__).parent / s) for s in sources},
            'dependencies': {k:v for k,v in versions().items() if k in (
                ('python','numpy','pandas','scipy','scikit-learn','numba','joblib','threadpoolctl','igraph','leidenalg')
                if stage=='communities' else ('python','numpy','pandas','numba','joblib','threadpoolctl'))}}


def data_settings(cfg):
    return {k:cfg[k] for k in ('years','expected_counts','self_trade')}


def bind_manifest(directory, identity):
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    path = directory / 'manifest.json'
    if path.exists() and json.loads(path.read_text()) != identity:
        raise ValueError(f'Incompatible checkpoint: {path}. Do not mix runs; use a new out_dir.')
    if not path.exists(): atomic_json(path, identity)


@contextlib.contextmanager
def stage_lock(out, name):
    """Advisory lock releases automatically even if Slurm kills the process."""
    d = Path(out) / 'locks'; d.mkdir(parents=True, exist_ok=True)
    with (d / (name + '.lock')).open('w') as f:
        try: fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f'{name} is already running in this output directory.') from exc
        try: yield
        finally: fcntl.flock(f.fileno(), fcntl.LOCK_UN)
