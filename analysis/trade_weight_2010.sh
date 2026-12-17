#!/bin/bash
#SBATCH --job-name=gtn_scale_2010
#SBATCH --time=01:00:00
#SBATCH --mem=6G
#SBATCH --cpus-per-task=1
#SBATCH --output=scale2010-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p runs
cd "$(mktemp -d "runs/trade_weight_2010_${SLURM_JOB_ID:-local}.XXXXXXXX")"
export GTN_RUN="${GTN_RUN:?Set GTN_RUN to the repository root}"
export PYTHONPATH="$GTN_RUN" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR="$PWD/mpl_cache" NUMBA_CACHE_DIR="$PWD/numba_cache"
"${GTN_PYTHON:-python}" -u - <<'PY'
import json
import os
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from gtn.core import row_distances, row_normalize
from gtn.data import chapter_tensor, load_year


def evaluate(flows, codes, nodes, frozen, side):
    totals = flows.sum(axis=2)
    assert (totals.sum(axis=1) > 0).all()
    shares = totals / totals.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(shares.sum(axis=1), 1, rtol=0, atol=1e-12)
    profiles = row_normalize(flows)
    records = []
    for a, b in combinations(range(len(codes)), 2):
        d = row_distances(profiles[a], profiles[b])
        w = (shares[a] + shares[b]) / 2
        active = w > 0
        one = (shares[a] > 0) ^ (shares[b] > 0)
        records.append((side, codes[a], codes[b], 1-d.mean(), frozen[a,b],
                        1-d[active].mean(), 1-w@d, active.sum(), w.max(),
                        1/(w@w), w[one]@d[one]))
    pairs = pd.DataFrame(records, columns=['side','chapter_a','chapter_b','equal_all',
        'archived','equal_union','trade_weighted','active_union','max_weight',
        'effective_economies','one_active_weighted_distance'])
    vals = pairs[['equal_all','equal_union','trade_weighted']].to_numpy()
    assert np.isfinite(vals).all() and vals.min() >= -1e-12 and vals.max() <= 1+1e-12
    np.testing.assert_allclose(pairs.equal_all,pairs.archived,atol=1e-12,rtol=0)
    neighbours = []
    for code in codes:
        frame = pairs[(pairs.chapter_a==code)|(pairs.chapter_b==code)].copy()
        frame['other'] = np.where(frame.chapter_a==code,frame.chapter_b,frame.chapter_a)
        top = {}
        for name in ['equal_all','equal_union','trade_weighted']:
            top[name] = frame.sort_values([name,'other'],ascending=[False,True]).other.iloc[:5].tolist()
        for reference in ['equal_all','equal_union']:
            shared = len(set(top[reference]) & set(top['trade_weighted']))
            neighbours.append((side,code,reference,' '.join(top[reference]),
                               ' '.join(top['trade_weighted']),shared))
    near = pd.DataFrame(neighbours,columns=['side','chapter','reference','reference_top5',
                                            'weighted_top5','shared_top5'])
    summaries = []
    for ref in ['equal_all','equal_union']:
        delta = pairs.trade_weighted - pairs[ref]
        counts = near.loc[near.reference == ref,'shared_top5']
        summaries.append(dict(side=side,reference=ref,pairs=len(pairs),
            spearman=pairs.trade_weighted.corr(pairs[ref],method='spearman'),
            mean_top5_overlap=counts.mean()/5, chapters_all_five=(counts==5).sum(),
            chapters_none=(counts==0).sum(), median_weighted_minus_reference=delta.median(),
            median_abs_difference=delta.abs().median(),median_effective_economies=pairs.effective_economies.median(),
            max_archive_error=(pairs.equal_all-pairs.archived).abs().max()))
    detail = pd.DataFrame(dict(side=side,chapter=np.repeat(codes,len(nodes)),
        economy=np.tile(nodes,len(codes)),trade_value=totals.ravel(),chapter_share=shares.ravel()))
    return pairs, near, pd.DataFrame(summaries), detail


def plot(pairs, near):
    fig, axes = plt.subplots(2,2,figsize=(7,6),constrained_layout=True,sharex='row',sharey='row')
    for col,(side,color) in enumerate([('export','#256597'),('import','#ac601e')]):
        p = pairs[pairs.side==side]
        ax = axes[0,col]
        ax.plot([0,1],[0,1],lw=.7,color='.55')
        ax.scatter(p.equal_all,p.trade_weighted,s=4,alpha=.23,color=color,
                   linewidths=0,rasterized=True)
        ax.set(title=side.capitalize(),xlabel='Equal-weight similarity',aspect='equal',
               xlim=(0,1),ylim=(0,1))
        sub = near[near.side == side]
        for ref,offset,shade,label in [('equal_all',-.2,color,'All economies'),
                                      ('equal_union',.2,'0.65','Active union')]:
            n = sub.loc[sub.reference==ref,'shared_top5'].value_counts().reindex(range(6),fill_value=0)
            axes[1,col].bar(n.index+offset,n,width=.38,color=shade,label=label)
        axes[1,col].set(xlabel='Shared neighbours in top five',xticks=range(6))
    axes[0,0].set_ylabel('Trade-weighted similarity')
    axes[1,0].set_ylabel('Number of chapters')
    axes[1,0].legend(title='Equal-weight reference',fontsize=8,frameon=False)
    fig.savefig('trade_weight_2010.pdf')
    plt.close(fig)


run = Path(os.environ['GTN_RUN'])
cfg = json.loads((run/'config_frozen.json').read_text())
assert cfg['snapshot_year']==2010 and cfg['self_trade']=='keep'
base = run/cfg['out_dir']
prep = base/'prepared'
labels = json.loads((prep/'labels.json').read_text())
codes = [str(c).zfill(2) for c in labels['chapters']]
nodes = labels['nodes']
w = chapter_tensor(load_year(prep,2010),labels)
assert w.shape==(96,234,234) and len(set(codes))==96 and len(set(nodes))==234
assert np.isfinite(w).all() and (w>=0).all()
results = []
for side in ['export','import']:
    frozen = np.load(base/'communities'/'official_chapters_2010'/f'S_chapter_{side}.npy')
    assert frozen.shape==(96,96)
    results.append(evaluate(w if side=='export' else w.transpose(0,2,1),codes,nodes,frozen,side))
    print(side,'verified 4560 chapter pairs',flush=True)
pairs, near, summary, detail = [pd.concat(frames,ignore_index=True) for frames in zip(*results)]
names = ['pairs.csv','neighbours.csv','summary.csv','economy_shares.csv','trade_weight_2010.pdf']
for frame,name in zip([pairs,near,summary,detail],names):
    frame.to_csv(name,index=False)
plot(pairs,near)
output = Path('trade_weight_2010_results.zip')
with ZipFile(output.with_suffix('.tmp'),'w',ZIP_DEFLATED) as z:
    for name in names:
        z.write(name)
output.with_suffix('.tmp').replace(output)
print(summary.to_string(index=False))
print('RESULT:',output.resolve(),flush=True)
PY
