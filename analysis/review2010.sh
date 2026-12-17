#!/bin/bash
#SBATCH --job-name=gtn_r1_2010
#SBATCH --time=01:00:00
#SBATCH --mem=6G
#SBATCH --cpus-per-task=1
#SBATCH --output=r1-%j.log
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p runs
cd "$(mktemp -d runs/chapter2010.XXXXXXXX)"
pwd
RUN="${GTN_RUN:?Set GTN_RUN to the repository root}"
export GTN_RUN="$RUN" PYTHONPATH="$RUN" NUMBA_CACHE_DIR="$PWD/numba_cache"
"${GTN_PYTHON:-python}" -u - <<'PY'
from itertools import combinations
from pathlib import Path
import os,json
import numpy as np
import pandas as pd
from gtn.core import row_distances,row_normalize
from gtn.data import chapter_tensor,load_year

run=Path(os.environ['GTN_RUN'])
cfg=json.loads((run/'config_frozen.json').read_text())
base=run/cfg['out_dir']
prep=base/'prepared'
labels=json.loads((prep/'labels.json').read_text())
codes=labels['chapters']
a=chapter_tensor(load_year(prep,2010),labels)
assert a.shape==(96,234,234) and cfg['snapshot_year']==2010 and cfg['self_trade']=='keep'
flat=a.reshape(len(codes),-1)
norm=np.linalg.norm(flat,axis=1)
assert np.all(norm>0)
normalized=flat/norm[:,None]
cosine=normalized@normalized.T
summaries=[]
for side in ['export','import']:
    p=row_normalize(a if side=='export' else a.transpose(0,2,1))
    active=p.sum(axis=2)>0
    frozen=np.load(base/'communities'/'official_chapters_2010'/f'S_chapter_{side}.npy')
    assert frozen.shape==(96,96)
    records=[]
    for i,j in combinations(range(len(codes)),2):
        both=active[i]&active[j]
        mismatch=active[i]^active[j]
        union=int(both.sum()+mismatch.sum())
        distances=row_distances(p[i],p[j])
        mismatch_term=mismatch.sum()/(234*np.sqrt(2))
        partner_term=distances[both].sum()/234
        total=mismatch_term+partner_term
        np.testing.assert_allclose(total,1-frozen[i,j],rtol=0,atol=1e-12)
        records.append((codes[i],codes[j],both.sum(),mismatch.sum(),234-union,mismatch_term,partner_term,total,
                        mismatch_term/total if total else np.nan,1-total*234/union if union else np.nan,cosine[i,j],both.sum()/union if union else np.nan))
    df=pd.DataFrame(records,columns=['chapter_a','chapter_b','both_active','one_active','both_inactive','mismatch_distance','partner_distance','distance','mismatch_share','union_similarity','raw_flow_cosine','participant_jaccard'])
    df.to_csv(f'pairs_{side}.csv',index=False)
    share=df.mismatch_share.dropna()
    fixed=1-df.distance
    union=df.union_similarity
    overlap=[]
    for code in codes:
        m=(df.chapter_a==code)|(df.chapter_b==code)
        # Stable tie break by the pair enumeration order for both rankings.
        overlap.append(len(set(fixed[m].nlargest(5).index)&set(union[m].nlargest(5).index))/5)
    summaries.append(dict(side=side,pairs=len(df),positive_distances=len(share),mismatch_share_median=share.median(),
                          mismatch_share_p10=share.quantile(.1),mismatch_share_p90=share.quantile(.9),
                          mismatch_majority_fraction=(share>.5).mean(),rank_spearman=fixed.rank().corr(union.rank()),
                          rho_fixed_vs_raw_cosine=fixed.corr(df.raw_flow_cosine,method='spearman'),
                          rho_fixed_vs_participation=fixed.corr(df.participant_jaccard,method='spearman'),
                          mean_top5_neighbour_overlap=np.mean(overlap)))
    print(side,'verified',len(records),'pairs',flush=True)
pd.DataFrame(summaries).to_csv('summary.csv',index=False)
from zipfile import ZipFile,ZIP_DEFLATED
with ZipFile('review2010_results.zip','w',ZIP_DEFLATED) as z:
    for name in ['summary.csv','pairs_export.csv','pairs_import.csv']:
        z.write(name)
print(pd.DataFrame(summaries).to_string(index=False))
PY
