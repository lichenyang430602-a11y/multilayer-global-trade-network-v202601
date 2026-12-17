#!/bin/bash
#SBATCH --job-name=gtn_share_2010
#SBATCH --time=01:00:00
#SBATCH --mem=6G
#SBATCH --cpus-per-task=1
#SBATCH --output=share2010-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p runs
cd "$(mktemp -d "runs/economy_share_2010_${SLURM_JOB_ID:-local}.XXXXXXXX")"
export GTN_RUN="${GTN_RUN:?Set GTN_RUN to the repository root}"
export PYTHONPATH="$GTN_RUN" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR="$PWD/mpl_cache" NUMBA_CACHE_DIR="$PWD/numba_cache"
"${GTN_PYTHON:-python}" -u - <<'PY'
import json
import os
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from gtn.data import chapter_tensor, load_year


def cosine_rows(x):
    unit = x / np.linalg.norm(x, axis=1, keepdims=True)
    return np.clip(unit @ unit.T, 0, 1)


def analyse(w, codes, nodes, archived, side, raw_cosine):
    # w[chapter, focal economy, partner]; imports use transposed flow matrices.
    totals = w.sum(axis=2)
    chapter_total = totals.sum(axis=1, keepdims=True)
    assert np.all(chapter_total > 0)
    shares = totals / chapter_total
    np.testing.assert_allclose(shares.sum(axis=1), 1, atol=1e-12, rtol=0)
    active = (totals > 0).astype(int)
    common = active @ active.T
    counts = active.sum(axis=1)
    jaccard = common / (counts[:, None] + counts[None, :] - common)
    measures = dict(economy_share_cosine=cosine_rows(shares),
                    participation_jaccard=jaccard, bilateral_flow_cosine=raw_cosine)
    i, j = np.triu_indices(len(codes), 1)
    pairs = pd.DataFrame(dict(side=side, chapter_a=codes[i], chapter_b=codes[j],
                              js_similarity=archived[i,j]))
    rows, near = [], []
    def top_five(matrix, index):
        # Primary sort by decreasing score, secondary sort by HS chapter code.
        order = np.lexsort((codes, -matrix[index]))
        return list(codes[order[order != index][:5]])
    js_top = [top_five(archived, k) for k in range(len(codes))]
    for name, matrix in measures.items():
        pairs[name] = matrix[i,j]
        overlap = []
        for k, code in enumerate(codes):
            top = top_five(matrix, k)
            shared = len(set(js_top[k]) & set(top))
            overlap.append(shared)
            near.append((side, code, name, ' '.join(js_top[k]), ' '.join(top), shared))
        rows.append(dict(side=side, baseline=name, n_pairs=len(i),
                         spearman=pairs.js_similarity.corr(pairs[name], method='spearman'),
                         mean_top5_overlap=np.mean(overlap)/5))
    detail = pd.DataFrame(dict(side=side, chapter=np.repeat(codes, len(nodes)),
                               economy=np.tile(nodes,len(codes)), share=shares.ravel()))
    return pairs, rows, near, detail


def plot(summary):
    labels = dict(economy_share_cosine='Economy shares (cosine)',
                  participation_jaccard='Active economies (Jaccard)',
                  bilateral_flow_cosine='Bilateral flows (cosine)')
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.8), sharey=True, constrained_layout=True)
    for ax, key, title, limits in zip(axes, ['spearman','mean_top5_overlap'],
            ['Spearman correlation', 'Mean top-five overlap'], [(-1.04,1.04),(-.04,1.04)]):
        for side, offset, marker, color in [('export',-.12,'o','#256597'),('import',.12,'s','#b66813')]:
            values = summary[summary.side == side].set_index('baseline').loc[list(labels), key]
            ax.scatter(values, np.arange(len(labels))+offset, label=side.capitalize(),
                       marker=marker, color=color)
        ax.axvline(0, color='.8', lw=.7)
        ax.set(xlabel=title, xlim=limits, yticks=range(3), yticklabels=list(labels.values()))
        ax.grid(axis='x', alpha=.2)
    axes[0].set_ylim(2.55,-.55)
    axes[1].legend(loc='upper center', bbox_to_anchor=(.5,1.32), ncol=2, frameon=False)
    fig.savefig('benchmark_2010.pdf')
    plt.close(fig)


run = Path(os.environ['GTN_RUN'])
cfg = json.loads((run/'config_frozen.json').read_text())
base = run/cfg['out_dir']
prep = base/'prepared'
labels = json.loads((prep/'labels.json').read_text())
codes = np.array([str(x).zfill(2) for x in labels['chapters']])
nodes = labels['nodes']
weights = chapter_tensor(load_year(prep,2010),labels)
assert cfg['snapshot_year']==2010 and cfg['self_trade']=='keep'
assert weights.shape==(96,234,234) and len(set(codes))==96 and len(set(nodes))==234
assert np.isfinite(weights).all() and (weights>=0).all()
raw_cosine = cosine_rows(weights.reshape(96,-1))
pair_tables, summary_rows, neighbours, share_tables = [], [], [], []
for side in ['export','import']:
    frozen = np.load(base/'communities'/'official_chapters_2010'/f'S_chapter_{side}.npy')
    assert frozen.shape==(96,96) and np.isfinite(frozen).all()
    np.testing.assert_allclose(frozen,frozen.T,atol=1e-12,rtol=0)
    oriented = weights if side=='export' else weights.transpose(0,2,1)
    pairs, rows, near, detail = analyse(oriented,codes,nodes,frozen,side,raw_cosine)
    pair_tables.append(pairs)
    summary_rows.extend(rows)
    neighbours.extend(near)
    share_tables.append(detail)
summary = pd.DataFrame(summary_rows)
assert np.isfinite(summary.spearman).all()
summary.to_csv('summary.csv',index=False)
pd.concat(pair_tables).to_csv('pairs.csv',index=False)
pd.concat(share_tables).to_csv('economy_shares.csv',index=False)
pd.DataFrame(neighbours,columns=['side','chapter','baseline','js_top5','baseline_top5',
                                 'shared_top5']).to_csv('neighbours.csv',index=False)
plot(summary)
output = Path('economy_share_2010_results.zip')
with ZipFile(output.with_suffix('.tmp'),'w',ZIP_DEFLATED) as z:
    for name in ['summary.csv','pairs.csv','neighbours.csv','economy_shares.csv','benchmark_2010.pdf']:
        z.write(name)
output.with_suffix('.tmp').replace(output)
print(summary.to_string(index=False))
print('RESULT:', output.resolve(), flush=True)
PY
