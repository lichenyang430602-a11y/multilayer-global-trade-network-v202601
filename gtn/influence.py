"""Annual fixed-universe impact, shock and role sensitivity. Year/block resumes.
No raw data read; no all-years edge lists; no duplicate PageRank for roles.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits
from .core import row_normalize, row_distances, loo_impacts
from .data import load_year, layer_matrix, chapter_tensor
from .util import (log, atomic_npz, atomic_json, bind_manifest, stage_identity, n_jobs)


def one_layer(w,previous,damping,tol,max_iter):
    result=np.zeros((len(w),6))
    for side,a,b in ((0,w,previous),(1,w.T,previous.T)):
        result[:,side]=loo_impacts(np.ascontiguousarray(a),damping,tol,max_iter)
        result[:,2+side]=row_distances(row_normalize(a),row_normalize(b))
        result[:,4+side]=a.sum(axis=1)
    return result


def ranks(scores):
    return scores.rank(axis=0,ascending=False,method='min').astype('Int64')


def display_labels(cfg,nodes):
    from collections import Counter
    df=pd.read_csv(cfg['country_metadata'])
    mapping=dict(zip(df.country_code.astype(int),df.country_iso3.astype(str)))
    raw={int(i):mapping.get(int(i),str(i)) for i in nodes}; counts=Counter(raw.values())
    return {i:s if counts[s]==1 else f'{s}_{i}' for i,s in raw.items()}


def save_scores(arr,labels,tables,cfg):
    tables.mkdir(parents=True,exist_ok=True)
    nodes=labels['nodes']; years=labels['years']; names=display_labels(cfg,nodes)
    specs=[('export','baseline'),('export','shocked'),('import','baseline'),('import','shocked'),
           ('supplier','baseline'),('supplier','shocked'),('demand','baseline'),('demand','shocked')]
    cumulative=[]; long=[]
    for z,(side,metric) in enumerate(specs):
        a=arr[:,:,z].copy()
        if metric=='shocked': a[0]=np.nan
        scores=pd.DataFrame(a.T,index=pd.Index(nodes,name='econ_baci'),columns=years)
        rank=ranks(scores)
        scores.to_csv(tables/f'score_{side}_{metric}_by_baci.csv')
        rank.to_csv(tables/f'rank_{side}_{metric}_by_baci.csv')
        for i,node in enumerate(nodes):
            cumulative.append(dict(econ_baci=node,label=names[node],side=side,metric=metric,
                cumulative_score=float(scores.loc[node].sum()),n_years=int(scores.loc[node].notna().sum())))
            for yi,y in enumerate(years):
                value=rank.at[node,y]
                long.append(dict(econ_baci=node,label=names[node],side=side,metric=metric,year=y,
                                 score=a[yi,i],rank=float(value) if pd.notna(value) else np.nan))
    pd.DataFrame(cumulative).to_csv(tables/'cumulative_scores.csv',index=False)
    pd.DataFrame(long).to_csv(tables/'annual_scores_long.csv',index=False)
    pd.DataFrame(dict(econ_baci=nodes,label=[names[i] for i in nodes])).to_csv(tables/'economy_labels.csv',index=False)


def run(cfg,level='product'):
    if level not in ('product','chapter'): raise ValueError(level)
    prepared=Path(cfg['out_dir'])/'prepared'; out=Path(cfg['out_dir'])/'influence'/level
    settings={k:cfg[k] for k in ('damping','pagerank_tol','pagerank_max_iter')}; settings['level']=level
    identity=stage_identity(cfg,f'influence_{level}',['core.py','influence.py'],settings)
    bind_manifest(out,identity)
    if (out/'COMPLETE').exists(): log(f'Influence {level} already complete.'); return
    labels=json.loads((prepared/'labels.json').read_text()); years=labels['years']; n=len(labels['nodes'])
    units=len(labels['products'] if level=='product' else labels['chapters'])
    totals=np.load(prepared/'economy_year_trade.npy',allow_pickle=False)
    annual=np.zeros((len(years),n,8)); jobs=n_jobs(); blocksize=32
    # Compile once before workers. No expensive work on import.
    tiny=np.array([[0.,1.],[2.,0.]]); loo_impacts(tiny)
    for yi,y in enumerate(years):
        yearfile=out/f'annual_{y}.npz'
        if yearfile.exists():
            with np.load(yearfile,allow_pickle=False) as z: a=z['scores']
            valid=a.copy()
            if yi==0: valid[:,1::2]=0
            if a.shape!=(n,8) or not np.isfinite(valid).all(): raise ValueError(f'Invalid {yearfile}')
            annual[yi]=a; log(f'Influence {level} {y}: cached'); continue
        log(f'Influence {level} {y}: loading compact yearly data')
        current=load_year(prepared,y); previous=load_year(prepared,years[yi-1]) if yi else None
        if level=='chapter':
            current=chapter_tensor(current,labels)
            previous=chapter_tensor(previous,labels) if previous is not None else np.zeros_like(current)
        cache=out/'checkpoints'/str(y); cache.mkdir(parents=True,exist_ok=True)
        numerator=np.zeros((n,8))

        def task(u,current=current,previous=previous):
            w=layer_matrix(current,u,n) if level=='product' else current[u]
            if level=='product': old=layer_matrix(previous,u,n) if previous is not None else np.zeros_like(w)
            else: old=previous[u]
            try: return one_layer(w,old,cfg['damping'],cfg['pagerank_tol'],cfg['pagerank_max_iter'])
            except Exception as exc: raise RuntimeError(f'{level} layer {u}, year {y}: {exc}') from exc

        with threadpool_limits(limits=1):
            for start in range(0,units,blocksize):
                end=min(start+blocksize,units); checkpoint=cache/f'{start:05d}_{end:05d}.npz'
                if checkpoint.exists():
                    with np.load(checkpoint,allow_pickle=False) as z: a=z['components']
                    if a.shape!=(end-start,n,6) or not np.isfinite(a).all(): raise ValueError(f'Corrupt {checkpoint}')
                else:
                    a=np.stack(Parallel(n_jobs=jobs,prefer='threads')(delayed(task)(u) for u in range(start,end)))
                    if not np.isfinite(a).all(): raise ArithmeticError(f'Nonfinite {level}/{y}/{start}')
                    atomic_npz(checkpoint,components=a)
                # Sum in fixed layer order, independent of worker count.
                for layer in a:
                    ie,ii,se,si,ve,vi=layer.T
                    numerator[:,0]+=ve*ie; numerator[:,1]+=ve*ie*se
                    numerator[:,2]+=vi*ii; numerator[:,3]+=vi*ii*si
                    numerator[:,4]+=ve*ii; numerator[:,5]+=ve*ii*se
                    numerator[:,6]+=vi*ie; numerator[:,7]+=vi*ie*si
                if start==0 or end%256==0 or end==units: log(f'{level} {y}: {end}/{units} layers')
        denominator=totals[yi][:,[0,0,1,1,0,0,1,1]]
        score=np.divide(numerator,denominator,out=np.zeros_like(numerator),where=denominator>0)
        if np.any(score[:,1::2]>score[:,0::2]+1e-12): raise ArithmeticError('Shock exceeds baseline.')
        if yi==0: score[:,1::2]=np.nan
        annual[yi]=score; atomic_npz(yearfile,scores=score)
        del current,previous
    save_scores(annual,labels,out/'tables',cfg)
    atomic_json(out/'COMPLETE',identity); log(f'Influence {level} complete.')
