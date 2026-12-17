"""Temporal curves, pointwise permutation envelopes, and full flow-figure data."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from .core import row_normalize, js_walk, pairwise
from .data import load_year, layer_matrix, chapter_tensor
from .util import (log, atomic_npz, atomic_json, atomic_npy, bind_manifest, stage_identity, n_jobs)


def series(a):
    """Both an optional final-year comparator and all three manuscript references.
    initial[0], yoy[0], final[-1] omitted because they are trivial/undefined.
    """
    p=row_normalize(a); pooled=row_normalize(a.sum(axis=0)); t=len(a)
    result={k:np.full(t,np.nan) for k in ('initial','yoy','pooled','final')}
    for i in range(t):
        if i: result['initial'][i]=js_walk(p[i],p[0]); result['yoy'][i]=js_walk(p[i],p[i-1])
        result['pooled'][i]=js_walk(p[i],pooled)
        if i<t-1: result['final'][i]=js_walk(p[i],p[-1])
    return result


def permutation_null(a,years,n_perm=1000,seed=0):
    p=row_normalize(a); s=pairwise(p); t=len(years)
    rng=np.random.RandomState(seed)
    draws=np.full((n_perm,t,2),np.nan)
    for j in range(n_perm):
        order=rng.permutation(t)
        draws[j,1:,0]=s[order[1:],order[:-1]]
        draws[j,1:,1]=s[order[1:],order[0]]
    rows=[]
    for r,reference in enumerate(('yoy','initial')):
        for i in range(1,t):
            values=draws[:,i,r]
            rows.append(dict(year=years[i],reference=reference,mean=values.mean(),
                             lower=np.percentile(values,2.5),upper=np.percentile(values,97.5)))
    return pd.DataFrame(rows),draws


def run(cfg):
    prepared=Path(cfg['out_dir'])/'prepared'; out=Path(cfg['out_dir'])/'temporal'
    labels=json.loads((prepared/'labels.json').read_text())
    identity=stage_identity(cfg,'temporal',['core.py','data.py','temporal.py','taxonomy.py'],
                            {k:cfg[k] for k in ('example_products','snapshot_year','seed','n_permutations')})
    bind_manifest(out,identity)
    if (out/'COMPLETE').exists(): log('Temporal complete; nothing to recompute.'); return
    years=labels['years']; n=len(labels['nodes']); products=labels['products']
    nc=len(labels['chapters']); ns=len(labels['sections'])
    examples=cfg['example_products']
    if any(p not in products for p in examples): raise ValueError('Example product absent.')
    panels=[('aggregate','all')]+[('product',p) for p in examples]
    panels += [('chapter',c) for c in labels['chapters']]+[('section',s) for s in labels['sections']]
    # About 1.6 GB for the final sample, not 30 years of raw pandas rows.
    arrays=np.zeros((len(panels),len(years),n,n),dtype=np.float64)
    cs=np.asarray(labels['section_of_chapter']); flows=out/'flow_examples'; flows.mkdir(exist_ok=True)
    for yi,y in enumerate(years):
        d=load_year(prepared,y); chapters=chapter_tensor(d,labels)
        sections=np.zeros((ns,n,n))
        for c in range(nc): sections[cs[c]]+=chapters[c]
        arrays[0,yi]=chapters.sum(axis=0)
        for j,p in enumerate(examples): arrays[j+1,yi]=layer_matrix(d,products.index(p),n)
        start=1+len(examples); arrays[start:start+nc,yi]=chapters
        arrays[start+nc:,yi]=sections
        if y==cfg['snapshot_year']:
            for j,(level,code) in enumerate(panels):
                if level=='product' or (level=='chapter' and code in ('29','19')) or (level=='section' and code in ('VI','IV')):
                    w=arrays[j,yi]; atomic_npy(flows/f'{level}_{code}_{y}.npy',w)
                    i,k=np.nonzero(w)
                    pd.DataFrame(dict(source=np.asarray(labels['nodes'])[i],target=np.asarray(labels['nodes'])[k],
                                      weight=w[i,k])).to_csv(flows/f'{level}_{code}_{y}_full_edges.csv',index=False)
        log(f'Temporal aggregation: {y}')
    all_rows=[]
    def task(j):
        level,code=panels[j]; rows=[]
        for side in ('export','import'):
            a=arrays[j] if side=='export' else arrays[j].transpose(0,2,1)
            result=series(a)
            for yi,y in enumerate(years):
                rows.append(dict(level=level,code=code,side=side,year=y,**{k:v[yi] for k,v in result.items()}))
        return rows
    for result in Parallel(n_jobs=n_jobs(),prefer='threads')(delayed(task)(j) for j in range(len(panels))):
        all_rows.extend(result)
    df=pd.DataFrame(all_rows); df.to_csv(out/'temporal_series.csv',index=False)
    for side in ('export','import'):
        a=arrays[0] if side=='export' else arrays[0].transpose(0,2,1)
        env,draws=permutation_null(a,years,cfg['n_permutations'],cfg['seed'])
        env['side']=side; env.to_csv(out/f'null_{side}.csv',index=False)
        atomic_npz(out/f'null_draws_{side}.npz',draws=draws,years=np.asarray(years))
    box=[]
    for (side,code),g in df[df.level=='chapter'].groupby(['side','code']):
        v=g.yoy.dropna().to_numpy()
        box.append(dict(side=side,chapter=code,min=v.min(),q25=np.percentile(v,25),median=np.median(v),
                        mean=v.mean(),q75=np.percentile(v,75),max=v.max(),n=len(v)))
    pd.DataFrame(box).to_csv(out/'chapter_persistence_summary.csv',index=False)
    atomic_json(out/'COMPLETE',identity); log('Temporal results complete.')
