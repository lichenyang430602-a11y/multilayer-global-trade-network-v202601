#!/bin/bash
#SBATCH --job-name=gtn_yoy_bench
#SBATCH --time=02:00:00
#SBATCH --mem=6G
#SBATCH --cpus-per-task=1
#SBATCH --output=yoy-bench-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p runs
cd "$(mktemp -d "runs/yoy_benchmark_${SLURM_JOB_ID:-local}.XXXXXXXX")"
export GTN_RUN="${GTN_RUN:?Set GTN_RUN to the repository root}"
export PYTHONPATH="$GTN_RUN" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR="$PWD/mpl_cache" NUMBA_CACHE_DIR="$PWD/numba_cache"
"${GTN_PYTHON:-python}" -u - <<'PY'
import json
import os
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from gtn.core import row_normalize, row_distances
from gtn.data import load_year, chapter_tensor


def sign(x):
    return np.where(x > 1e-12, 1, np.where(x < -1e-12, -1, 0))


def compare(old, new):
    result = {}
    x, y = old.ravel(), new.ravel()
    norm = np.linalg.norm(x)*np.linalg.norm(y)
    result['raw_cosine'] = x.dot(y)/norm if norm else np.nan
    for side, a, b in [('export',old,new),('import',old.T,new.T)]:
        p, q = row_normalize(a), row_normalize(b)
        one = (p.sum(axis=1)>0) ^ (q.sum(axis=1)>0)
        tv = 0.5*np.abs(p-q).sum(axis=1)
        tv[one] = 1/np.sqrt(2)
        result['tv_'+side] = 1-tv.mean()
        result['js_'+side] = 1-row_distances(p,q).mean()
    for metric in ('js','tv'):
        result[metric+'_gap'] = result[metric+'_import']-result[metric+'_export']
    return result


def collect(prep, labels):
    section = np.asarray(labels['section_of_chapter'])
    keys = [('aggregate','all')] + [('chapter',str(c)) for c in labels['chapters']]
    keys += [('section',str(c)) for c in labels['sections']]
    old = None
    rows = []
    for year in labels['years']:
        chapters = chapter_tensor(load_year(prep,year),labels)
        sections = np.zeros((len(labels['sections']),*chapters.shape[1:]))
        for i, matrix in enumerate(chapters):
            sections[section[i]] += matrix
        new = [chapters.sum(axis=0), *chapters, *sections]
        if old is not None:
            for (level,code),a,b in zip(keys,old,new):
                rows.append(dict(level=level,code=code,year=year,**compare(a,b)))
        old = new
        print('Processed',year,flush=True)
    return pd.DataFrame(rows)


def summarize(g):
    j,t = sign(g.js_gap),sign(g.tv_gap)
    return dict(n=len(g),js_positive=int((j>0).sum()),tv_positive=int((t>0).sum()),
                js_ties=int((j==0).sum()),tv_ties=int((t==0).sum()),
                same_sign=int((j==t).sum()),opposite_sign=int((j*t<0).sum()),
                js_gap_median=g.js_gap.median(),tv_gap_median=g.tv_gap.median(),
                median_abs_gap_change=(g.tv_gap-g.js_gap).abs().median())


def report(df):
    summary = pd.DataFrame([dict(level=l,**summarize(g)) for l,g in df.groupby('level')])
    layers = []
    for (level,code),g in df.groupby(['level','code']):
        d = dict(level=level,code=code,**summarize(g))
        for side in ['export','import']:
            d['rho_js_tv_'+side] = g['js_'+side].corr(g['tv_'+side],method='spearman')
            d['rho_js_raw_'+side] = g['js_'+side].corr(g.raw_cosine,method='spearman')
        layers.append(d)
    fig,axes = plt.subplots(3,1,figsize=(6.5,6),sharex=True,sharey=True,constrained_layout=True)
    yearly=[]
    for ax,level in zip(axes,['aggregate','section','chapter']):
        g=df[df.level==level]
        for metric,style,color in [('js','-','#205689'),('tv','--','#ab5c0b')]:
            med = g.groupby('year')[metric+'_gap'].median()
            ax.plot(med.index,med.values,style,color=color,label={'js':'JS-Walk','tv':'Row-wise TV'}[metric])
            yearly.extend((level,y,metric,v) for y,v in med.items())
        ax.axhline(0,color='0.6',lw=.6)
        ax.set_title({'aggregate':'Aggregate network','section':'Median across sections',
                      'chapter':'Median across chapters'}[level],loc='left',fontsize=10)
    axes[0].legend(frameon=False,ncol=2)
    axes[1].set_ylabel('Import minus export similarity')
    axes[-1].set_xlabel('Ending year of adjacent-year comparison')
    fig.savefig('temporal_gaps.pdf')
    plt.close(fig)
    files=['comparisons.csv','summary.csv','by_layer.csv','figure_data.csv','temporal_gaps.pdf']
    for frame,name in zip([df,summary,pd.DataFrame(layers),
            pd.DataFrame(yearly,columns=['level','year','metric','median_gap'])],files):
        frame.to_csv(name,index=False)
    output=Path('yoy_benchmark_results.zip')
    with ZipFile(output.with_suffix('.tmp'),'w',ZIP_DEFLATED) as z:
        for name in files:
            z.write(name)
    output.with_suffix('.tmp').replace(output)
    print(summary.to_string(index=False))
    print('RESULT:',output.resolve(),flush=True)


run=Path(os.environ['GTN_RUN'])
cfg=json.loads((run/'config_frozen.json').read_text())
base=run/cfg['out_dir']
prep=base/'prepared'
labels=json.loads((prep/'labels.json').read_text())
assert cfg['self_trade']=='keep' and labels['years']==list(range(1995,2025))
assert [len(labels[k]) for k in ('nodes','chapters','sections')]==[234,96,21]
df=collect(prep,labels)
idx=['level','code','year']
ref=pd.read_csv(base/'temporal'/'temporal_series.csv',dtype={'code':str})
ref=ref[ref.level.isin(df.level.unique()) & (ref.year>1995)].pivot(index=idx,columns='side',values='yoy')
check=df.set_index(idx)
assert len(check)==29*118 and check.index.is_unique and set(check.index)==set(ref.index)
for side in ['export','import']:
    np.testing.assert_allclose(check['js_'+side],ref.loc[check.index,side],atol=1e-12,rtol=0)
print('Verified both sides against temporal_series.csv',flush=True)
report(df)
PY
