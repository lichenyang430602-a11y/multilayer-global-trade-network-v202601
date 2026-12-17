"""HS6 RCA fitness, simultaneous Tacchella recurrence (original v6 equations).
Log-sum-exp on the nonzero binary incidence graph; fixed iteration count.
A rank unchanged for one iteration is NOT treated as convergence.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit
from joblib import Parallel, delayed
from .data import load_year
from .util import (log, atomic_npz, atomic_json, bind_manifest, stage_identity, n_jobs)
from .influence import ranks


@njit(cache=True, nogil=True)
def _logsum(x):
    peak=x.max()
    return peak+np.log(np.exp(x-peak).sum())


@njit(cache=True, nogil=True)
def _fitness(m,n_iter):
    ni,np_=m.shape
    rptr=np.zeros(ni+1,np.int64); cptr=np.zeros(np_+1,np.int64)
    for i in range(ni): rptr[i+1]=rptr[i]+m[i].sum()
    for j in range(np_): cptr[j+1]=cptr[j]+m[:,j].sum()
    ridx=np.empty(rptr[-1],np.int64); cidx=np.empty(cptr[-1],np.int64)
    for i in range(ni):
        z=rptr[i]
        for j in range(np_):
            if m[i,j]: ridx[z]=j; z+=1
    for j in range(np_):
        z=cptr[j]
        for i in range(ni):
            if m[i,j]: cidx[z]=i; z+=1
    lf=np.zeros(ni); lq=np.zeros(np_); half=np.zeros(ni)
    residual=0.0
    for it in range(n_iter):
        nf=np.empty(ni); nq=np.empty(np_)
        for i in range(ni): nf[i]=_logsum(lq[ridx[rptr[i]:rptr[i+1]]])
        for j in range(np_): nq[j]=-_logsum(-lf[cidx[cptr[j]:cptr[j+1]]])
        nf-=(_logsum(nf)-np.log(ni)); nq-=(_logsum(nq)-np.log(np_))
        residual=np.max(np.abs(nf-lf)); lf=nf; lq=nq
        if it+1==max(1,n_iter//2): half=lf.copy()
    return lf,half,residual


def from_rca(m,n_iter=1000):
    m=np.asarray(m,dtype=np.bool_)
    active_i=m.any(axis=1); active_p=m.any(axis=0)
    scores=np.zeros(len(m)); half=np.zeros(len(m)); logs=np.full(len(m),-np.inf)
    if not active_i.any(): return scores,half,logs,0.0
    logf,loghalf,residual=_fitness(np.ascontiguousarray(m[np.ix_(active_i,active_p)]),n_iter)
    scores[active_i]=np.exp(logf); half[active_i]=np.exp(loghalf); logs[active_i]=logf
    return scores,half,logs,float(residual)


def run(cfg):
    prepared=Path(cfg['out_dir'])/'prepared'; out=Path(cfg['out_dir'])/'fitness'
    identity=stage_identity(cfg,'fitness',['fitness.py','influence.py'],{'iterations':cfg['fitness_iterations']})
    bind_manifest(out,identity)
    if (out/'COMPLETE').exists(): log('Fitness complete.'); return
    labels=json.loads((prepared/'labels.json').read_text()); nodes=labels['nodes']; years=labels['years']
    n,p=len(nodes),len(labels['products']); from_rca(np.array([[1,0],[1,1]],bool),4)
    def task(y):
        target=out/f'{y}.npz'
        if target.exists():
            with np.load(target,allow_pickle=False) as z: return y,{k:z[k] for k in z.files}
        d=load_year(prepared,y)
        prod=np.repeat(np.arange(p),np.diff(d['offsets']))
        x=np.zeros((n,p)); np.add.at(x,(d['src'],prod),d['v'])
        rt=x.sum(axis=1,keepdims=True); ct=x.sum(axis=0,keepdims=True); total=x.sum()
        export_share=np.divide(x,rt,out=np.zeros_like(x),where=rt>0)
        global_share=ct/total
        rca=np.divide(export_share,global_share,out=np.zeros_like(x),where=global_share>0)
        score,half,log_score,residual=from_rca(rca>=1,cfg['fitness_iterations'])
        result=dict(score=score,half_score=half,log_score=log_score,residual=np.array(residual))
        atomic_npz(target,**result); log(f'Fitness: {y} done'); return y,result
    results=Parallel(n_jobs=min(n_jobs(),len(years)),prefer='threads')(delayed(task)(y) for y in years)
    scores=pd.DataFrame(index=pd.Index(nodes,name='econ_baci')); log_scores=scores.copy(); rows=[]
    for y,d in results:
        scores[y]=d['score']; log_scores[y]=d['log_score']
        # Ranking log fitness avoids underflow turning small nonzero fitness into ties.
        final=pd.Series(d['log_score']).rank(ascending=False,method='min')
        half=pd.Series(d['half_score']).rank(ascending=False,method='min')
        rows.append(dict(year=y,iterations=cfg['fitness_iterations'],log_step_residual=float(d['residual']),
                         ranks_changed_since_half=int(np.count_nonzero(final.to_numpy()!=half.to_numpy()))))
    scores=scores[years]; log_scores=log_scores[years]
    scores.to_csv(out/'fitness_score_by_baci.csv'); log_scores.to_csv(out/'fitness_log_score_by_baci.csv')
    ranks(log_scores).to_csv(out/'fitness_rank_by_baci.csv')
    pd.DataFrame(rows).to_csv(out/'iteration_diagnostics.csv',index=False)
    atomic_json(out/'COMPLETE',identity)
