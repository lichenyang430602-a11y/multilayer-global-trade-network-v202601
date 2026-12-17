"""Eqs. 3.1-3.5 and 3.13: base-2 JS-Walk; fixed-N isolate-node PageRank.

Numba only removes Python overhead. No smoothing/log1p in JS-Walk; all arrays
are float64. Isolating an economy does not change the teleport universe.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
from numba import njit
from joblib import Parallel, delayed
from .util import atomic_npy, log


def row_normalize(w):
    w = np.asarray(w, dtype=np.float64)
    totals = w.sum(axis=-1, keepdims=True)
    return np.divide(w, totals, out=np.zeros_like(w), where=totals > 0)


@njit(cache=True, nogil=True)
def row_distances(p, q):
    n = p.shape[0]
    result = np.zeros(n)
    for i in range(n):
        js = 0.0
        for j in range(p.shape[1]):
            a, b = p[i,j], q[i,j]
            m = (a+b)*0.5
            if a > 0: js += 0.5*a*np.log2(a/m)
            if b > 0: js += 0.5*b*np.log2(b/m)
        result[i] = np.sqrt(max(0.0, min(1.0, js)))
    return result


@njit(cache=True, nogil=True)
def js_walk(p, q):
    return 1.0 - row_distances(p, q).mean()


def pairwise(p, jobs=1, cache=None, chunk=16):
    """Full unthresholded affinity. Atomically saved upper row-block checkpoints.
    Caller binds the cache to an input + method manifest before using it.
    """
    p = np.ascontiguousarray(p, dtype=np.float64)
    m = len(p)
    if m < 1: raise ValueError('No profiles.')
    js_walk(p[0], p[0])  # compile once before worker threads
    if cache: Path(cache).mkdir(parents=True, exist_ok=True)
    s = np.zeros((m,m), dtype=np.float64)

    def work(start):
        end = min(start+chunk,m)
        path = Path(cache)/f'rows_{start:05d}_{end:05d}.npy' if cache else None
        if path and path.exists():
            block = np.load(path, allow_pickle=False)
            if block.shape != (end-start,m) or not np.isfinite(block).all():
                raise ValueError(f'Corrupt similarity checkpoint: {path}')
        else:
            block = np.zeros((end-start,m))
            for i in range(start,end):
                block[i-start,i] = 1.0
                for j in range(i+1,m): block[i-start,j] = js_walk(p[i],p[j])
            if path: atomic_npy(path, block)
        return start, block

    starts = list(range(0,m,chunk))
    # Bounded results; deterministic assembly; no giant list of pair tuples.
    for pos in range(0,len(starts),max(1,jobs*2)):
        block_starts = starts[pos:pos+max(1,jobs*2)]
        results = Parallel(n_jobs=jobs, prefer='threads')(
            delayed(work)(start) for start in block_starts)
        for start,block in results: s[start:start+len(block)] = block
        if cache: log(f'Similarity: {min(pos+len(block_starts),len(starts))}/{len(starts)} blocks')
    s += np.triu(s,1).T
    if not np.isfinite(s).all(): raise ArithmeticError('Nonfinite similarity.')
    return np.clip(s,0,1)


@njit(cache=True, nogil=True)
def _csr(w):
    n = len(w); count = 0
    for i in range(n):
        for j in range(n):
            if w[i,j] > 0: count += 1
    ptr = np.zeros(n+1,np.int64); idx = np.empty(count,np.int64); val = np.empty(count)
    z = 0
    for i in range(n):
        for j in range(n):
            if w[i,j] > 0:
                idx[z] = j; val[z] = w[i,j]; z += 1
        ptr[i+1] = z
    return ptr,idx,val


@njit(cache=True, nogil=True)
def _pr_csr(ptr, idx, values, removed, damping, tol, max_iter):
    n = len(ptr)-1
    probabilities = np.zeros(len(values)); dangling = np.zeros(n,np.bool_)
    for i in range(n):
        total = 0.0
        if i != removed:
            for z in range(ptr[i],ptr[i+1]):
                if idx[z] != removed: total += values[z]
        if total == 0: dangling[i] = True
        else:
            for z in range(ptr[i],ptr[i+1]):
                if idx[z] != removed: probabilities[z] = values[z]/total
    x = np.full(n,1.0/n)
    for it in range(max_iter):
        mass = 0.0
        for i in range(n):
            if dangling[i]: mass += x[i]
        nxt = np.full(n,((1-damping)+damping*mass)/n)
        for i in range(n):
            if not dangling[i]:
                for z in range(ptr[i],ptr[i+1]):
                    nxt[idx[z]] += damping*x[i]*probabilities[z]
        err = np.abs(nxt-x).sum()
        x = nxt
        if err < tol: return x/x.sum()
    raise RuntimeError('PageRank failed global L1 convergence tolerance.')


def pagerank(w, damping=.85, tol=1e-12, max_iter=10000):
    w = np.asarray(w,dtype=np.float64)
    if w.ndim != 2 or w.shape[0] != w.shape[1] or not len(w):
        raise ValueError('Need nonempty square adjacency.')
    if not np.isfinite(w).all() or np.any(w<0): raise ValueError('Invalid weights.')
    return _pr_csr(*_csr(w),-1,damping,tol,max_iter)


@njit(cache=True, nogil=True)
def loo_impacts(w, damping=.85, tol=1e-12, max_iter=10000):
    """Sparse power iteration, mathematically same as zeroing row+column.
    Only already-isolated nodes are skipped (their effect is exactly zero).
    """
    n = len(w)
    if n < 2: raise ValueError('Need at least two economies.')
    ptr,idx,val = _csr(w)
    baseline = _pr_csr(ptr,idx,val,-1,damping,tol,max_iter)
    result = np.zeros(n)
    for i in range(n):
        active = False
        for j in range(n):
            if w[i,j] > 0 or w[j,i] > 0: active = True; break
        if not active: continue
        removed = _pr_csr(ptr,idx,val,i,damping,tol,max_iter)
        difference = 0.0
        for j in range(n):
            if j != i: difference += abs(baseline[j]-removed[j])
        result[i] = difference/(n-1)
    return result
