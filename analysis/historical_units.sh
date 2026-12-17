#!/bin/bash
#SBATCH --job-name=gtn_units
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --output=units-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p runs
cd "$(mktemp -d "runs/historical_units_${SLURM_JOB_ID:-local}.XXXXXXXX")"
export GTN_RUN="${GTN_RUN:?Set GTN_RUN to the repository root}"
export PYTHONPATH="$GTN_RUN" MPLBACKEND=Agg MPLCONFIGDIR="$PWD/mpl" NUMBA_CACHE_DIR="$PWD/numba"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"${GTN_PYTHON:-python}" -u - <<'PY'
import json, os
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from gtn.data import load_year, chapter_tensor
from gtn.core import row_normalize, js_walk
root=Path(os.environ["GTN_RUN"])
base=root/json.loads((root/"config_frozen.json").read_text())["out_dir"]
prep=base/"prepared"
meta=json.loads((prep/"labels.json").read_text())
nodes=list(map(int,meta["nodes"]))
years=meta["years"]
assert len(set(nodes))==len(nodes)==234 and years==list(range(1995,2025))
ref=pd.read_csv(base/"temporal/temporal_series.csv").query('level=="aggregate"').set_index(["year","side"])
specs={"frozen":[], "bel_lux":[(58,56,442)],"sudan":[(736,729,728)],"both":[(58,56,442),(736,729,728)]}
prev={}
rows=[]
for year in years:
    w=chapter_tensor(load_year(prep,year),meta).sum(axis=0)
    for spec,groups in specs.items():
        idx=np.arange(len(nodes))
        for group in groups:
            for code in group:
                idx[nodes.index(code)]=nodes.index(group[0])
        combined=np.zeros_like(w)
        np.add.at(combined,(idx[:,None],idx[None,:]),w)
        np.testing.assert_allclose(combined.sum(),w.sum(),rtol=1e-12)
        for side,a in (("export",combined),("import",combined.T)):
            key=(spec,side)
            profile=row_normalize(a)
            if key in prev:
                value=js_walk(prev[key],profile)
                frozen=ref.loc[(year,side),"yoy"]
                if spec=="frozen":
                    np.testing.assert_allclose(value,frozen,atol=1e-11,rtol=0)
                rows.append((year-1,year,side,spec,value,frozen,value-frozen))
            prev[key]=profile
    print("Verified",year,flush=True)
df=pd.DataFrame(rows,columns=["start","end","side","scheme","similarity","frozen","change"])
df.to_csv("annual_comparison.csv",index=False)
fig,axes=plt.subplots(2,2,figsize=(6.5,4.6),layout="constrained")
for ax,(side,scheme) in zip(axes.flat,[(s,g) for s in ("export","import") for g in ("bel_lux","sudan")]):
    center=1999 if scheme=="bel_lux" else 2012
    g=df[(df.side==side)&(df.scheme==scheme)&df.end.between(center-2,center+2)]
    ax.plot(g.end,g.frozen,"o-",label="Frozen")
    ax.plot(g.end,g.similarity,"s--",label="Common unit")
    ax.set_xticks(g.end)
    ax.set_title(side.capitalize()+" / "+("Belgium–Luxembourg" if scheme=="bel_lux" else "Sudan"))
    ax.set_ylabel("YoY similarity")
    ax.set_xlabel("End year")
axes[0,0].legend(fontsize=7)
fig.savefig("historical_units.pdf")
out=Path("historical_units_results.zip")
with ZipFile(out.with_suffix(".tmp"),"w",ZIP_DEFLATED) as z:
    for name in ("annual_comparison.csv","historical_units.pdf"): z.write(name)
out.with_suffix(".tmp").replace(out)
print("RESULT:",out.resolve())
PY
