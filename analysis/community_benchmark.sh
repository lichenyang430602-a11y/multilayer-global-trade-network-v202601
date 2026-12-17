#!/bin/bash
#SBATCH --job-name=gtn_comm_bench
#SBATCH --time=08:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --output=comm-bench-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p runs
cd "$(mktemp -d "runs/community_benchmark_${SLURM_JOB_ID:-local}.XXXXXXXX")"
export GTN_RUN="${GTN_RUN:?Set GTN_RUN to the repository root}"
export PYTHONPATH="$GTN_RUN" OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4
export MPLBACKEND=Agg MPLCONFIGDIR="$PWD/mpl_cache" NUMBA_CACHE_DIR="$PWD/numba_cache"
"${GTN_PYTHON:-python}" -u - <<'PY'
import json
import os
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score as ari, normalized_mutual_info_score as nmi
from threadpoolctl import threadpool_limits
from gtn.communities import spectral, aggregate_tensor, contingency, dominant
from gtn.data import chapter_tensor, load_year


def flow_cosine(w):
    # Keep the frozen pooled tensor read-only; only the Gram matrix is materialised.
    x = w.reshape(len(w),-1)
    gram = x @ x.T
    norm = np.sqrt(np.diag(gram))
    if np.any(norm<=0):
        raise ValueError('Undefined cosine for empty layer')
    gram /= norm[:,None]
    gram /= norm[None,:]
    np.clip(gram,0,1,out=gram)
    np.fill_diagonal(gram,1)
    return gram

def assignments(keys, groups):
    return pd.DataFrame(dict(chapter=keys,community=groups))

def read_labels(path, key, codes):
    d=pd.read_csv(path,dtype={key:str})
    assert not d[key].duplicated().any() and set(d[key])==set(codes)
    return d.set_index(key).loc[codes]

def tab(ass):
    return contingency(ass,21)[0]

def col_signature(m):
    return sorted(tuple(col) for col in np.asarray(m).T)

scores, memberships, tables, provenance = [], [], [], []
def evaluate(task,side,seed,codes,ref,js,cos):
    for name,left,right in [('JS vs HS',js,ref),('Cosine vs HS',cos,ref),('JS vs cosine',js,cos)]:
        scores.append(dict(task=task,side=side,seed=seed,comparison=name,n=len(ref),
            ARI=ari(left,right),NMI=nmi(left,right,average_method='arithmetic')))
    memberships.append(pd.DataFrame(dict(task=task,side=side,seed=seed,unit=codes,
                                         hs=ref,js=js,cosine=cos)))

def keep_table(task,side,method,ass):
    table=tab(ass)
    tables.append(table.rename_axis('section').reset_index().assign(task=task,side=side,method=method))
    return table

def main():
    run=Path(os.environ['GTN_RUN'])
    cfg=json.loads((run/'config_frozen.json').read_text())
    base=run/cfg['out_dir']
    prep=base/'prepared'
    com=base/'communities'
    labels=json.loads((prep/'labels.json').read_text())
    yr=cfg['snapshot_year']
    codes=np.asarray(labels['chapters'])
    products=np.asarray(labels['products'])
    sections=np.asarray(labels['sections'])[labels['section_of_chapter']]
    pc=codes[labels['chapter_of_product']]
    ps=sections[labels['chapter_of_product']]
    seed=cfg['seed']
    assert (yr,len(codes),len(products),cfg['k_chapter'],cfg['k_section'],seed)==(2010,96,5018,96,21,0)
    assert labels['years']==list(range(1995,2025)) and cfg['self_trade']=='keep'
    snap=com/'official_chapters_2010'
    cosine=flow_cosine(chapter_tensor(load_year(prep,yr),labels))
    for s in [seed,1,2,3,4]:
        raw=spectral(cosine,21,s,cfg['official_spectral_n_init'])
        for side in ['export','import']:
            S=np.load(snap/f'S_chapter_{side}.npy')
            baseline=read_labels(snap/f'labels_{side}.csv','chapter',codes).community.to_numpy()
            js=spectral(S,21,s,cfg['official_spectral_n_init'])
            if s==seed:
                print('2010',side,'refit vs archived ARI',ari(js,baseline),flush=True)
                # Match benchmark refit to refit; use original archived assignments for artwork audit.
                keep_table('2010 official chapters',side,'JS',assignments(codes,baseline))
                keep_table('2010 official chapters',side,'cosine',assignments(codes,raw))
            evaluate('2010 official chapters',side,s,codes,sections,js,raw)

    pooled=np.load(prep/'pooled_W.npy',mmap_mode='r')
    assert pooled.shape==(5018,234,234)
    print('Computing pooled HS6 raw cosine',flush=True)
    sim=flow_cosine(pooled)
    raw_ch=spectral(sim,96,seed,cfg['spectral_n_init'])
    del sim
    merged=aggregate_tensor(pooled,raw_ch,96)
    raw_sec=spectral(flow_cosine(merged),21,seed,cfg['spectral_n_init'])[raw_ch]
    for side in ['export','import']:
        js=read_labels(com/f'product_labels_{side}.csv','product',products)
        for task,hs,jlab,clab in [('Pooled HS6 to chapters',pc,js.new_chapter,raw_ch),
                                  ('Pooled HS6 to sections',ps,js.new_section,raw_sec)]:
            evaluate(task,side,seed,products,hs,jlab.to_numpy(),clab)
        for method,section_lab in [('JS',js.new_section.to_numpy()),('cosine',raw_sec)]:
            ass=assignments(codes,[dominant(section_lab[pc==ch]) for ch in codes])
            table=keep_table('Pooled HS6 majority',side,method,ass)
            if method=='JS':
                stored=pd.read_csv(com/f'hierarchy_majority_contingency_{side}.csv',index_col=0)
                np.testing.assert_array_equal(table.to_numpy(),stored.loc[table.index].to_numpy())
    # Use a single colour scale for all four export-side contingency tables.
    exports = [t for t in tables if t['side'].iat[0]=='export']
    fig,axes=plt.subplots(2,2,figsize=(8,7),constrained_layout=True)
    cols=list(range(1,22))
    vmax=max(t[cols].to_numpy().max() for t in exports)
    for ax,t in zip(axes.ravel(),exports):
        im=ax.imshow(t[cols],vmin=0,vmax=vmax,cmap='Blues',aspect='auto')
        ax.set(title=t['task'].iat[0]+' · '+t['method'].iat[0],xlabel='Community (size order)',
               xticks=[0,4,9,14,20],xticklabels=[1,5,10,15,21],
               yticks=range(21),yticklabels=t.section)
        ax.tick_params(labelsize=7)
    fig.colorbar(im,ax=axes,label='Number of official HS chapters',shrink=.8)
    fig.savefig('export_contingencies.pdf')
    plt.close(fig)
    score=pd.DataFrame(scores)
    score.to_csv('partition_scores.csv',index=False)
    pd.concat(memberships).to_csv('memberships.csv',index=False)
    pd.concat(tables).to_csv('contingencies.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(8.2,3.4),sharey=True,constrained_layout=True)
    for ax,side in zip(axes,['export','import']):
        sub=score[(score.seed==seed)&(score.side==side)]
        for offset,(name,g) in zip([-.22,0,.22],sub.groupby('comparison',sort=False)):
            ax.bar(np.arange(3)+offset,g.ARI,width=.21,label=name)
        ax.axhline(0,color='.5',lw=.6)
        ax.set(xticks=range(3),xticklabels=['2010 chapters','HS6 → chapters','HS6 → sections'],title=side.capitalize())
        ax.tick_params(axis='x',labelrotation=18)
    axes[0].set_ylabel('Adjusted Rand index')
    axes[1].legend(frameon=False,fontsize=8)
    fig.savefig('community_benchmark.pdf')
    plt.close(fig)
    print(score[score.seed==seed].to_string(index=False),flush=True)
    output=Path('community_benchmark_results.zip')
    with ZipFile(output.with_suffix('.tmp'),'w',ZIP_DEFLATED) as z:
        for name in ['partition_scores.csv','memberships.csv','contingencies.csv','community_benchmark.pdf','export_contingencies.pdf']:
            z.write(name)
    output.with_suffix('.tmp').replace(output)
    print('RESULT:',output.resolve(),flush=True)

with threadpool_limits(limits=4,user_api='blas'):
    main()
PY
