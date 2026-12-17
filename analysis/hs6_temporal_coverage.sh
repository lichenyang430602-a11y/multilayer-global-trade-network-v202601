#!/bin/bash
#SBATCH --job-name=hs6_yoy
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=04:00:00
#SBATCH --output=hs6-yoy-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p runs
cd "$(mktemp -d "runs/hs6_yoy_${SLURM_JOB_ID:-local}.XXXXXXXX")"
export GTN_RUN="${GTN_RUN:?Set GTN_RUN to the repository root}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg MPLCONFIGDIR="$PWD/mpl_cache"
"${GTN_PYTHON:-python}" -u - <<'PY'
import json
import os
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

root = Path(os.environ["GTN_RUN"])
cfg = json.loads((root/"config_frozen.json").read_text())
base = root/cfg["out_dir"]
meta = json.loads((base/"prepared/labels.json").read_text())
years = np.array(meta["years"])
products = np.array([f"{int(x):06d}" for x in meta["products"]])
nodes = np.array(meta["nodes"])
n = len(nodes)
assert np.array_equal(years, np.arange(1995,2025))
assert len(set(products)) == len(products) == 5018 and len(set(nodes)) == n == 234
eps = 1e-12
records, coverage, members = [], [], []
samples = ["all_valid", "fixed_products", "same_products_all_rows", "persistent_rows"]
for start in range(0,len(products),32):
    end = min(start+32,len(products))
    codes = products[start:end]
    shape = (len(years),len(codes),n,2)
    distances = np.empty(shape)
    trade = np.empty(shape)
    for yi,year in enumerate(years):
        path = base/"influence/product/checkpoints"/str(year)/f"{start:05d}_{end:05d}.npz"
        with np.load(path,allow_pickle=False) as archive:
            block = archive["components"]
        assert block.shape == (len(codes),n,6), path
        distances[yi] = block[:,:,2:4]
        trade[yi] = block[:,:,4:6]
    assert np.isfinite(trade).all() and np.all(trade>=0)
    assert np.isfinite(distances[1:]).all() and np.all((distances[1:]>=0)&(distances[1:]<=1))
    volume = trade.sum(axis=2)
    np.testing.assert_allclose(volume[:,:,0],volume[:,:,1],rtol=1e-10,atol=1e-8)
    active = volume[:,:,0]>0
    valid = active[1:] & active[:-1]
    fixed = active.all(axis=0)
    core = (trade>0).all(axis=(0,3))
    count = core.sum(axis=1)
    matched = count>0
    assert np.all(~matched | fixed)
    unit, node = np.where(core)
    members.append(pd.DataFrame(dict(hs6=codes[unit],econ_baci=nodes[node])))
    core_volume = (trade*core[None,:,:,None]).sum(axis=2)
    for yi,year in enumerate(years):
        coverage.append(pd.DataFrame(dict(year=year,hs6=codes,world_value=volume[yi,:,0],
            active_exporters=(trade[yi,:,:,0]>0).sum(axis=1),active_importers=(trade[yi,:,:,1]>0).sum(axis=1),
            all_years_product=fixed,persistent_rows=count,core_export_value=core_volume[yi,:,0],
            core_import_value=core_volume[yi,:,1])))
    full = 1-distances[1:].mean(axis=2)
    total = (distances[1:]*core[None,:,:,None]).sum(axis=2)
    restricted = 1-np.divide(total,count[None,:,None],out=np.full_like(total,np.nan),where=count[None,:,None]>0)
    for name,mask,sim in zip(samples,[valid,fixed,matched,matched],[full,full,full,restricted]):
        iy,ip = np.where(np.broadcast_to(mask,valid.shape))
        records.append(pd.DataFrame(dict(sample=name,hs6=codes[ip],year=years[iy+1],
            rows=count[ip] if name=="persistent_rows" else n,
            export_similarity=sim[iy,ip,0],import_similarity=sim[iy,ip,1])))
    if start%512==0 or end==len(products):
        print("Processed HS6 products:",end,flush=True)

pairs = pd.concat(records,ignore_index=True)
pairs["gap"] = pairs.import_similarity-pairs.export_similarity
pairs["import_win"] = pairs.gap>eps
pairs["export_win"] = pairs.gap< -eps
pairs["tie"] = ~(pairs.import_win|pairs.export_win)
def counts(group):
    return group.agg(valid=("gap","size"),import_wins=("import_win","sum"),
                     export_wins=("export_win","sum"),ties=("tie","sum"),median_gap=("gap","median")).reset_index()
def fractions(table):
    table["import_win_share"] = table.import_wins.div(table.valid.where(table.valid>0))
    return table
grid = pd.MultiIndex.from_product([samples,products],names=["sample","hs6"])
prod = counts(pairs.groupby(["sample","hs6"])).set_index(["sample","hs6"]).reindex(grid).reset_index()
for col in ["valid","import_wins","export_wins","ties"]:
    prod[col] = prod[col].fillna(0).astype(int)
prod = fractions(prod)
prod["import_majority"] = 2*prod.import_wins>prod.valid
prod["export_majority"] = 2*prod.export_wins>prod.valid
prod["no_majority"] = (prod.valid>0)&~(prod.import_majority|prod.export_majority)
prod["eligible"] = prod.valid>0
annual = fractions(counts(pairs.groupby(["sample","year"])))
overall = fractions(counts(pairs.groupby("sample"))).merge(prod.groupby("sample").agg(
    eligible_products=("eligible","sum"),import_majority_products=("import_majority","sum"),
    export_majority_products=("export_majority","sum"),no_majority_products=("no_majority","sum")
).reset_index(),on="sample")
overall["import_majority_product_share"] = overall.import_majority_products/overall.eligible_products
assert np.all(overall.valid==overall.import_wins+overall.export_wins+overall.ties)
assert np.all(overall.eligible_products==overall.import_majority_products+overall.export_majority_products+overall.no_majority_products)
cov = pd.concat(coverage,ignore_index=True)
ref = pd.read_csv(base/"temporal/temporal_series.csv",dtype={"code":str})
ref = ref.loc[(ref.level=="product") & (ref.year>years[0]),["year","code","side","yoy"]].copy()
ref["hs6"] = ref.code.str.zfill(6)
audit = pairs.query('sample=="all_valid"').melt(id_vars=["year","hs6"],
    value_vars=["export_similarity","import_similarity"],value_name="recomputed")
audit["side"] = audit.variable.str.split("_").str[0]
audit = ref.merge(audit,on=["year","hs6","side"],how="left",validate="one_to_one")
assert len(audit)==116 and audit.recomputed.notna().all()
np.testing.assert_allclose(audit.yoy,audit.recomputed,atol=1e-11,rtol=0)
for name,df in [("overall.csv",overall),("by_year.csv",annual),("by_product.csv",prod),
                ("product_year.csv.gz",pairs),("coverage.csv.gz",cov),
                ("persistent_economies.csv.gz",pd.concat(members)),("archive_check.csv",audit)]:
    df.to_csv(name,index=False)
annual_cov = cov.groupby("year").agg(world=("world_value","sum"),export=("core_export_value","sum"),
                                        imports=("core_import_value","sum"),products=("world_value",lambda x:(x>0).sum()))
annual_cov["core_export_share"] = annual_cov.export/annual_cov.world
annual_cov["core_import_share"] = annual_cov.imports/annual_cov.world
annual_cov.to_csv("annual_coverage.csv")
fig,ax=plt.subplots(2,1,figsize=(6.5,5.8),layout="constrained")
labels=["All valid pairs","Products active every year","Matched products, all rows","Persistent focal rows"]
for name,label in zip(samples,labels):
    sub=annual[annual["sample"]==name].sort_values("year")
    ax[0].plot(sub.year,sub.import_win_share,label=label)
    vals=prod.loc[(prod["sample"]==name)&prod.eligible,"import_win_share"].sort_values()
    if len(vals):
        ax[1].step(vals,np.arange(1,len(vals)+1)/len(vals),where="post",label=label)
ax[0].set(xlabel="End year",ylabel="Fraction of product pairs of years\nwith higher import similarity",ylim=(0,1))
ax[1].set(xlabel="Fraction of valid years with higher import similarity",ylabel="Cumulative fraction of products",xlim=(0,1),ylim=(0,1))
ax[1].axvline(.5,color="grey",ls=":",lw=.8)
ax[0].legend(fontsize=7)
fig.savefig("hs6_temporal.pdf")
out=Path("hs6_temporal_results.zip")
with ZipFile(out.with_suffix(".tmp"),"w",ZIP_DEFLATED) as z:
    for path in sorted(Path(".").iterdir()):
        if path.suffix in (".csv",".gz",".pdf"): z.write(path)
out.with_suffix(".tmp").replace(out)
print(overall.to_string(index=False))
print("RESULT:",out.resolve())
PY
