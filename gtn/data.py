"""One streaming preparation pass. Later stages NEVER read the raw BACI table.

Rows are spooled to compact per-year files, then duplicate keys are summed one
year at a time. No whole-period pandas object or whole-period groupby exists.
"""
from __future__ import annotations
import csv
import json
import os
import re
import shutil
from pathlib import Path
import numpy as np
from .taxonomy import CHAPTER_TO_SECTION, HS_SECTION_LABELS
from .util import (log, file_hash, fingerprint, atomic_json, atomic_npy, atomic_npz,
                   data_settings, versions, n_jobs)

PACKED = np.dtype([('key','<u8'),('v','<f8')])


def normalise_int(value):
    s = re.sub(r'\.0+$','',str(value).strip())
    if not re.fullmatch(r'[0-9]+',s): raise ValueError(f'Not an integer code: {value!r}')
    return int(s)


def read_ids(path, column):
    with Path(path).open(newline='',encoding='utf-8-sig') as f:
        ids = [normalise_int(r[column]) for r in csv.DictReader(f)]
    if len(ids) != len(set(ids)): raise ValueError(f'Duplicate IDs in {path}')
    return np.array(sorted(ids),dtype=np.int64)


def universe(cfg):
    nodes = read_ids(cfg['economy_codes'],'country_code')
    products = read_ids(cfg['product_codes'],'code')
    codes = [f'{p:06d}' for p in products]
    if any(len(p)!=6 or p[:2] not in CHAPTER_TO_SECTION for p in codes):
        raise ValueError('Invalid/reserved chapter in product universe.')
    chapters = sorted({p[:2] for p in codes})
    sections = [s for s in HS_SECTION_LABELS if s in {CHAPTER_TO_SECTION[c] for c in chapters}]
    counts = [len(nodes),len(products),len(chapters),len(sections)]
    if counts != cfg['expected_counts']:
        raise ValueError(f'Universe counts {counts} != expected {cfg["expected_counts"]}')
    chapter_of_product = np.array([chapters.index(p[:2]) for p in codes],dtype=np.int64)
    section_of_chapter = np.array([sections.index(CHAPTER_TO_SECTION[c]) for c in chapters],dtype=np.int64)
    return nodes,products,chapters,sections,chapter_of_product,section_of_chapter


def _arrow_int(array):
    import pyarrow as pa
    import pyarrow.compute as pc
    if array.null_count: raise ValueError('Null integer/code column.')
    if pa.types.is_dictionary(array.type): array = array.dictionary_decode()
    if pa.types.is_integer(array.type):
        return array.to_numpy(zero_copy_only=False).astype(np.int64,copy=False)
    if pa.types.is_floating(array.type):
        values = array.to_numpy(zero_copy_only=False)
        if not np.isfinite(values).all() or np.any(values != np.floor(values)):
            raise ValueError('Nonfinite/noninteger numeric code.')
        return values.astype(np.int64)
    distinct = pc.unique(array)
    mapped = np.array([normalise_int(x) for x in distinct.to_pylist()],dtype=np.int64)
    indices = pc.index_in(array,value_set=distinct).to_numpy(zero_copy_only=False)
    return mapped[indices]


def iter_batches(path):
    path = Path(path)
    if path.suffix.lower()=='.csv':  # small fixtures and openly reproducible demos
        import pandas as pd
        for df in pd.read_csv(path,dtype={'k':str},usecols=['t','i','j','k','v'],chunksize=262144):
            yield {c:(df[c].map(normalise_int).to_numpy(np.int64) if c!='v'
                      else df[c].to_numpy(np.float64)) for c in ['t','i','j','k','v']}
        return
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.dataset as ds
    pa.set_cpu_count(n_jobs()); pa.set_io_thread_count(min(4,n_jobs()))
    dataset = ds.dataset(path,format='parquet')
    missing = set(['t','i','j','k','v'])-set(dataset.schema.names)
    if missing: raise ValueError(f'Missing columns: {sorted(missing)}')
    scanner = dataset.scanner(columns=['t','i','j','k','v'],batch_size=262144,
                              batch_readahead=1,fragment_readahead=1,use_threads=True)
    for batch in scanner.to_batches():
        if any(batch[c].null_count for c in ['t','i','j','k','v']):
            raise ValueError('Null input values. No rows silently discarded.')
        out = {c:_arrow_int(batch[c]) for c in ['t','i','j','k']}
        out['v'] = pc.cast(batch['v'],pa.float64(),safe=True).to_numpy(zero_copy_only=False)
        yield out


def map_ids(values,ids,label):
    pos = np.searchsorted(ids,values)
    good = pos < len(ids)
    if not good.all() or not np.array_equal(ids[pos],values):
        unknown = np.setdiff1d(np.unique(values),ids)
        raise ValueError(f'Observed {label} absent from frozen IDs: {unknown[:20]}')
    return pos


def compact(keys,values,n,p):
    order = np.argsort(keys,kind='stable')
    k = keys[order]; v = values[order]
    start = np.r_[0,np.flatnonzero(np.diff(k))+1]
    uniq = k[start]; sums = np.add.reduceat(v,start)
    products = (uniq//(n*n)).astype(np.int64)
    offsets = np.r_[0,np.cumsum(np.bincount(products,minlength=p))]
    return dict(offsets=offsets,src=((uniq//n)%n).astype(np.uint16),
                dst=(uniq%n).astype(np.uint16),v=sums), len(keys)-len(uniq)


def prepare(cfg):
    out = Path(cfg['out_dir'])/'prepared'; out.mkdir(parents=True,exist_ok=True)
    nodes,products,chapters,sections,ch_of_p,sec_of_ch = universe(cfg)
    n,p = len(nodes),len(products); years=cfg['years']
    path = Path(cfg['data_path'])
    if not path.is_file(): raise FileNotFoundError(path)
    identity = {'settings':data_settings(cfg),'input_sha256':file_hash(path),
                'economy_ids_sha256':file_hash(cfg['economy_codes']),
                'product_ids_sha256':file_hash(cfg['product_codes']),
                'source_sha256':file_hash(__file__)}
    identity['id']=fingerprint(identity)
    manifest = out/'manifest.json'
    if manifest.exists():
        existing=json.loads(manifest.read_text())
        if any(existing.get(k)!=v for k,v in identity.items()):
            raise ValueError('Prepared run differs. Choose a new out_dir, not old caches.')
        if (out/'COMPLETE').exists(): log('Preparation already complete; reusing verified run.'); return
    atomic_json(manifest,identity)
    spool = out/'_spool'; spool.mkdir(exist_ok=True)
    spool_ready=out/'spool_complete.json'
    if not spool_ready.exists():
        # A interrupted scan restarts the scan, never appends twice.
        for old in spool.glob('*.bin'): old.unlink()
        files={y:(spool/f'{y}.bin').open('wb') for y in years}
        counts={y:0 for y in years}; rows=0; outside=0; self_rows=0; zero_rows=0
        seen_n=set(); seen_p=set(); trade=0.0
        try:
            for bi,b in enumerate(iter_batches(path),1):
                v=b['v']; rows+=len(v)
                if not np.isfinite(v).all() or np.any(v<0):
                    raise ValueError('Nonfinite/negative values; refusing silent cleaning.')
                valid_year=np.isin(b['t'],years); outside+=int((~valid_year).sum())
                zero_rows+=int(np.count_nonzero((v==0)&valid_year))
                self_rows+=int(np.count_nonzero((b['i']==b['j'])&valid_year))
                # Zero rows have no flow; count them but do not store.
                keep=valid_year & (v>0)
                if cfg['self_trade']=='drop': keep &= b['i']!=b['j']
                t=b['t'][keep]; v=v[keep]
                i=map_ids(b['i'][keep],nodes,'economies'); j=map_ids(b['j'][keep],nodes,'economies')
                prod=map_ids(b['k'][keep],products,'products')
                seen_n.update(np.unique(i).tolist()); seen_n.update(np.unique(j).tolist()); seen_p.update(np.unique(prod).tolist())
                key=prod.astype(np.uint64)*(n*n)+i.astype(np.uint64)*n+j.astype(np.uint64)
                for y in np.unique(t):
                    mask=t==y; records=np.empty(int(mask.sum()),dtype=PACKED)
                    records['key']=key[mask]; records['v']=v[mask]
                    records.tofile(files[int(y)]); counts[int(y)]+=len(records)
                trade+=float(v.sum())
                if bi%50==0: log(f'Prepare scan: {rows:,} rows')
        finally:
            for f in files.values(): f.close()
        if any(counts[y]==0 for y in years): raise ValueError(f'Empty analysis years: {counts}')
        missing_n=sorted(set(range(n))-seen_n); missing_p=sorted(set(range(p))-seen_p)
        if missing_n or missing_p:
            raise ValueError(f'Frozen universe has unused IDs after policy: economies={nodes[missing_n]}, products={products[missing_p]}')
        report=dict(rows_scanned=rows,rows_outside_years=outside,self_trade_rows=self_rows,
                    self_trade_policy=cfg['self_trade'],zero_rows=zero_rows,
                    rows_by_year=counts,total_retained_trade=trade)
        atomic_json(spool_ready,report)
    report=json.loads(spool_ready.read_text())
    labels=dict(nodes=nodes.tolist(),products=[f'{x:06d}' for x in products],years=years,
                chapters=chapters,sections=sections,chapter_of_product=ch_of_p.tolist(),
                section_of_chapter=sec_of_ch.tolist(),self_trade=cfg['self_trade'])
    atomic_json(out/'labels.json',labels)
    yy=out/'years'; yy.mkdir(exist_ok=True)
    duplicates={}
    for y in years:
        target=yy/f'{y}.npz'; stat=yy/f'{y}.json'
        if target.exists() and stat.exists():
            duplicates[y]=json.loads(stat.read_text())['duplicate_rows_summed']; continue
        log(f'Compact year {y}')
        records=np.fromfile(spool/f'{y}.bin',dtype=PACKED)
        arrays,duplicate=compact(records['key'],records['v'],n,p)
        atomic_npz(target,**arrays)
        atomic_json(stat,dict(duplicate_rows_summed=int(duplicate),unique_rows=len(arrays['v']),
                             sha256=file_hash(target)))
        duplicates[y]=int(duplicate)
        del records,arrays
    # One pooled tensor + small annual totals are shared by all downstream stages.
    pooled=np.zeros((p,n,n),dtype=np.float64)
    volumes=np.zeros((len(years),p)); totals=np.zeros((len(years),n,2))
    for yi,y in enumerate(years):
        d=load_year(out,y)
        product_index=np.repeat(np.arange(p),np.diff(d['offsets']))
        np.add.at(pooled,(product_index,d['src'],d['dst']),d['v'])
        volumes[yi]=np.bincount(product_index,weights=d['v'],minlength=p)
        totals[yi,:,0]=np.bincount(d['src'],weights=d['v'],minlength=n)
        totals[yi,:,1]=np.bincount(d['dst'],weights=d['v'],minlength=n)
        del d,product_index
    atomic_npy(out/'pooled_W.npy',pooled)
    atomic_npy(out/'product_year_volume.npy',volumes)
    atomic_npy(out/'economy_year_trade.npy',totals)
    report['duplicate_rows_summed_by_year']=duplicates
    report['counts']=cfg['expected_counts']; report['versions']=versions()
    report['prepared_id']=identity['id']
    atomic_json(out/'preparation_report.json',report)
    # COMPLETE is written last, only after all analysis artifacts are present.
    atomic_json(out/'COMPLETE',{'prepared_id':identity['id']})
    shutil.rmtree(spool)
    log(f'Preparation complete: {out}')


def load_year(prepared,y):
    with np.load(Path(prepared)/'years'/f'{y}.npz',allow_pickle=False) as z:
        return {k:z[k] for k in z.files}


def layer_matrix(d,layer,n):
    a,b=d['offsets'][layer:layer+2]
    w=np.zeros((n,n),dtype=np.float64)
    w[d['src'][a:b],d['dst'][a:b]]=d['v'][a:b]
    return w


def chapter_tensor(d,labels):
    p=len(labels['products']); n=len(labels['nodes']); nc=len(labels['chapters'])
    prod=np.repeat(np.arange(p),np.diff(d['offsets']))
    ch=np.asarray(labels['chapter_of_product'])[prod]
    w=np.zeros((nc,n,n),dtype=np.float64)
    np.add.at(w,(ch,d['src'],d['dst']),d['v'])
    return w
