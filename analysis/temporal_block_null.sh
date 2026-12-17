#!/bin/bash
#SBATCH --job-name=gtn_block_null
#SBATCH --time=02:00:00
#SBATCH --mem=4G
#SBATCH --cpus-per-task=1
#SBATCH --output=block-null-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p runs
cd "$(mktemp -d "runs/temporal_block_${SLURM_JOB_ID:-local}.XXXXXXXX")"
export GTN_RUN="${GTN_RUN:?Set GTN_RUN to the repository root}"
export PYTHONPATH="$GTN_RUN" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR="$PWD/mpl_cache" NUMBA_CACHE_DIR="$PWD/numba_cache"
"${GTN_PYTHON:-python}" -u - <<'PY'
import json
import os
from pathlib import Path
from itertools import permutations, islice
from math import factorial
from zipfile import ZipFile, ZIP_DEFLATED
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from gtn.core import row_normalize, js_walk
from gtn.data import load_year, chapter_tensor

def evaluate(matrix, order, boundaries):
    # Positive values denote a steeper fall in similarity to 1995.
    x = np.arange(1, order.shape[1], dtype=float)
    x -= x.mean()
    drift = -(matrix[0, order[:,1:]] @ x) / (x @ x)
    adjacent = matrix[order[:,boundaries-1],order[:,boundaries]].mean(axis=1)
    return np.column_stack([drift, adjacent])

def enumerate_orders(matrices, length):
    n = matrices.shape[1]
    blocks = np.arange(n).reshape(-1,length)
    boundaries = np.arange(length,n,length)
    total = factorial(len(blocks)-1)
    draws = np.empty((total,3,2))
    orders = permutations(range(1,len(blocks)))
    offset = 0
    while batch := list(islice(orders,2048)):
        suffix = np.asarray(batch,dtype=int)
        indices = np.column_stack([np.zeros(len(batch),dtype=int),suffix])
        order = blocks[indices].reshape(len(batch),n)
        target = draws[offset:offset+len(batch)]
        for h,matrix in enumerate(matrices):
            target[:,h,:] = evaluate(matrix,order,boundaries)
        target[:,2,:] = target[:,:2,:].mean(axis=1)
        offset += len(batch)
    assert offset == total
    for h,matrix in enumerate(matrices):
        np.testing.assert_allclose(draws[0,h], evaluate(matrix,np.arange(n)[None,:],boundaries)[0])
    return draws

root = Path(os.environ["GTN_RUN"])
base = root/json.loads((root/"config_frozen.json").read_text())["out_dir"]
prep = base/"prepared"
meta = json.loads((prep/"labels.json").read_text())
years = np.asarray(meta["years"])
assert np.array_equal(years,np.arange(1995,2025)) and len(meta["nodes"])==234
annual = np.stack([chapter_tensor(load_year(prep,int(y)),meta).sum(axis=0) for y in years])
matrices = []
audit = []
pairs = []
ref = pd.read_csv(base/"temporal/temporal_series.csv")
for side,flows in [("export",annual),("import",annual.transpose(0,2,1))]:
    profiles = np.ascontiguousarray(row_normalize(flows))
    matrix = np.eye(len(years))
    for j in range(1,len(years)):
        for i in range(j):
            matrix[i,j] = matrix[j,i] = js_walk(profiles[i],profiles[j])
            pairs.append((side,years[i],years[j],matrix[i,j]))
    archived = ref[(ref.level=="aggregate")&(ref.side==side)].set_index("year").loc[years[1:]]
    for field,observed in [("initial",matrix[0,1:]),("yoy",np.diag(matrix,1))]:
        np.testing.assert_allclose(observed,archived[field],atol=1e-11,rtol=0)
        audit.extend(zip([side]*29,[field]*29,years[1:],observed,archived[field]))
    matrices.append(matrix)
matrices=np.stack(matrices)
pd.DataFrame(audit,columns=["side","reference","year","recomputed","frozen"]).to_csv("archive_check.csv",index=False)
pd.DataFrame(pairs,columns=["side","year_a","year_b","similarity"]).to_csv("year_pairs.csv",index=False)
print("Verified both sides and both temporal references",flush=True)
rows = []
fig,axes = plt.subplots(2,2,figsize=(6.5,4.6),layout="constrained")
for row,length in enumerate((3,5)):
    draws = enumerate_orders(matrices,length)
    for h,side in enumerate(("export","import","mean_of_sides")):
        for k,stat in enumerate(("negative_slope_to_1995","mean_similarity_at_joins")):
            values = draws[:,h,k]
            obs = values[0]
            exceed = np.count_nonzero(values>=obs-1e-12)
            lo,hi = np.quantile(values,[.025,.975])
            rows.append([length,side,stat,len(values),obs,values.mean(),lo,hi,exceed,exceed/len(values)])
            if h==2:
                ax=axes[row,k]
                ax.hist(values,bins=25,color="0.72")
                ax.axvline(obs,color="#a43628",lw=1.7,label="Observed")
                ax.set_title(f"{length}-year blocks")
                ax.set_xlabel(("Decline in similarity per year","Mean similarity at block joins")[k])
                ax.set_ylabel("Orders")
                ax.legend(frameon=False,fontsize=7)
    print("Enumerated",len(draws),"orders for block length",length,flush=True)
fig.savefig("temporal_block_null.pdf")
summary=pd.DataFrame(rows,columns=["block_years","side","statistic","orders","observed","null_mean",
    "null_q025","null_q975","at_least_observed","exact_upper_tail_p"])
summary.to_csv("block_summary.csv",index=False)
out=Path("temporal_block_null_results.zip")
with ZipFile(out.with_suffix(".tmp"),"w",ZIP_DEFLATED) as archive:
    for name in ["archive_check.csv","year_pairs.csv","block_summary.csv","temporal_block_null.pdf"]:
        archive.write(name)
out.with_suffix(".tmp").replace(out)
print(summary[summary.side=="mean_of_sides"].to_string(index=False))
print("RESULT:",out.resolve())
PY
