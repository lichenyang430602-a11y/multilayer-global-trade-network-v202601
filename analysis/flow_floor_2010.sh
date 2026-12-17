#!/bin/bash
#SBATCH --job-name=gtn_flow_floor
#SBATCH --time=02:00:00
#SBATCH --mem=6G
#SBATCH --cpus-per-task=1
#SBATCH --output=flow-floor-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p runs
cd "$(mktemp -d "runs/flow_floor_2010_${SLURM_JOB_ID:-local}.XXXXXXXX")"
export GTN_RUN="${GTN_RUN:?Set GTN_RUN to the repository root}"
export PYTHONPATH="$GTN_RUN" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR="$PWD/mpl_cache" NUMBA_CACHE_DIR="$PWD/numba_cache"
"${GTN_PYTHON:-python}" -u - <<'PY'
import json
import os
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from gtn.core import row_distances, row_normalize
from gtn.data import load_year


def compute(data, labels, archived):
    codes = np.asarray([str(c).zfill(2) for c in labels['chapters']])
    nc, n = len(codes), len(labels['nodes'])
    values = data['v']
    assert np.all(np.isfinite(values)) and np.all(values > 0)
    offsets = data['offsets']
    assert offsets[0] == 0 and offsets[-1] == len(values)
    ch = np.repeat(labels['chapter_of_product'], np.diff(offsets))
    a, b = np.triu_indices(nc, 1)
    pair_frames, neighbours, chapter_rows, summary = [], [], [], []
    for floor in (0, 1, 10):
        keep = values >= floor
        w = np.zeros((nc,n,n))
        np.add.at(w,(ch[keep],data['src'][keep],data['dst'][keep]),values[keep])
        retained = np.bincount(ch[keep],minlength=nc)
        edges = (w>0).sum(axis=(1,2))
        volume = w.sum(axis=(1,2))
        if floor == 0:
            original_count, original_edges, original_volume = retained, edges, volume
            original_active = {}
        if np.any(volume == 0):
            raise ValueError(f'Empty chapter at floor {floor}: {codes[volume == 0]}')
        np.testing.assert_allclose(volume.sum(), values[keep].sum(),rtol=1e-11)
        for side, flows in [('export',w),('import',w.transpose(0,2,1))]:
            ref = archived[side]
            p = row_normalize(flows)
            active = (flows.sum(axis=2)>0).sum(axis=1)
            if floor == 0:
                original_active[side] = active
            sim = np.eye(nc)
            for i,j in zip(a,b):
                sim[i,j] = sim[j,i] = 1-row_distances(p[i],p[j]).mean()
            if floor == 0:
                np.testing.assert_allclose(sim[a,b],ref[a,b],atol=1e-12,rtol=0)
            assert np.isfinite(sim).all()
            # Use the frozen baseline for ranking, including tie breaks at floor zero.
            if floor == 0:
                sim = ref
            base, filtered = ref[a,b], sim[a,b]
            change = filtered-base
            pair_frames.append(pd.DataFrame(dict(side=side,floor_usd=floor*1000,
                chapter_a=codes[a],chapter_b=codes[b],baseline=base,similarity=filtered,change=change)))
            overlaps = []
            for i,c in enumerate(codes):
                def nearest(scores):
                    order = np.lexsort((codes,-scores[i]))
                    return list(codes[order[order!=i][:5]])
                before, after = nearest(ref), nearest(sim)
                shared = len(set(before)&set(after))
                overlaps.append(shared)
                neighbours.append((side,floor*1000,c,' '.join(before),' '.join(after),shared))
                chapter_rows.append((side,floor*1000,c,original_count[i],retained[i],
                    original_volume[i],volume[i],original_edges[i],edges[i],original_active[side][i],active[i]))
            summary.append(dict(side=side,floor_usd=floor*1000,pairs=len(a),
                fraction_flows_retained=retained.sum()/original_count.sum(),
                fraction_trade_retained=volume.sum()/original_volume.sum(),
                fraction_chapter_edges_retained=edges.sum()/original_edges.sum(),
                active_chapter_economy_rows_lost=(original_active[side]-active).sum(),
                spearman=pd.Series(base).corr(pd.Series(filtered),method='spearman'),
                mean_top5_overlap=np.mean(overlaps)/5,median_abs_change=np.median(abs(change)),
                p95_abs_change=np.quantile(abs(change),.95),max_abs_change=max(abs(change))))
            print(side,'floor (USD)',floor*1000,'verified',len(a),'pairs',flush=True)
    chapters = pd.DataFrame(chapter_rows,columns=['side','floor_usd','chapter','initial_hs6_flows',
        'kept_hs6_flows','initial_value_thousand_usd','kept_value_thousand_usd','initial_chapter_edges',
        'kept_chapter_edges','initial_active_economies','kept_active_economies'])
    near = pd.DataFrame(neighbours,columns=['side','floor_usd','chapter','baseline_top5','filtered_top5','shared_top5'])
    return pd.DataFrame(summary),pd.concat(pair_frames),chapters,near


def save(summary,pairs,chapters,near):
    fig,ax = plt.subplots(1,2,figsize=(7.2,3.1),constrained_layout=True)
    cov = summary[summary.side=='export']
    x = np.arange(len(cov))
    for field,label,marker in [('fraction_flows_retained','HS6 flows','o'),
                               ('fraction_trade_retained','Trade value','s'),
                               ('fraction_chapter_edges_retained','Chapter edges','^')]:
        ax[0].plot(x,100*cov[field],marker=marker,label=label)
    for side,marker,color in [('export','o','#256597'),('import','s','#ac601e')]:
        sub = summary[summary.side==side]
        ax[1].plot(x,100*sub.mean_top5_overlap,marker=marker,color=color,label=side.capitalize())
    for axis,ylabel in zip(ax,['Retained (%)','Mean top-five overlap (%)']):
        axis.set(xticks=x,xticklabels=['0','1,000','10,000'],xlabel='Minimum HS6 flow (USD)',ylabel=ylabel)
        axis.legend(frameon=False,fontsize=8)
    fig.savefig('flow_floor_2010.pdf')
    plt.close(fig)
    names = ['summary.csv','pairs.csv','chapters.csv','neighbours.csv','flow_floor_2010.pdf']
    for table,name in zip((summary,pairs,chapters,near),names):
        table.to_csv(name,index=False)
    output = Path('flow_floor_2010_results.zip')
    with ZipFile(output.with_suffix('.tmp'),'w',ZIP_DEFLATED) as z:
        for name in names:
            z.write(name)
    output.with_suffix('.tmp').replace(output)
    print(summary.to_string(index=False))
    print('RESULT:',output.resolve(),flush=True)


run = Path(os.environ['GTN_RUN'])
cfg = json.loads((run/'config_frozen.json').read_text())
assert cfg['snapshot_year']==2010 and cfg['self_trade']=='keep'
base = run/cfg['out_dir']
prep = base/'prepared'
labels = json.loads((prep/'labels.json').read_text())
assert len(labels['nodes'])==234 and len(labels['chapters'])==96 and len(labels['products'])==5018
archived = {side:np.load(base/'communities'/'official_chapters_2010'/f'S_chapter_{side}.npy')
            for side in ('export','import')}
save(*compute(load_year(prep,2010),labels,archived))
PY
