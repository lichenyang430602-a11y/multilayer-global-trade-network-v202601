#!/bin/bash
#SBATCH --job-name=gtn_inf_bench
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=12:00:00
#SBATCH --output=inf-bench-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p runs
cd "$(mktemp -d "runs/influence_benchmark_${SLURM_JOB_ID:-local}.XXXXXXXX")"
export GTN_RUN="${GTN_RUN:?Set GTN_RUN to the repository root}"
export PYTHONPATH="$GTN_RUN" MPLBACKEND=Agg MPLCONFIGDIR="$PWD/mpl_cache" NUMBA_CACHE_DIR="$PWD/numba_cache"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"${GTN_PYTHON:-python}" -u - <<'PY'
import csv, gzip, json, os, shutil
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from gtn.core import pagerank
from gtn.data import load_year, layer_matrix

def rho(x,y):
    # Average ranks for ties. A constant vector has undefined correlation.
    if len(x)<3 or np.ptp(x)==0 or np.ptp(y)==0:
        return np.nan
    a=rankdata(x); b=rankdata(y)
    a-=a.mean(); b-=b.mean()
    return (a@b)/np.sqrt((a@a)*(b@b))

root=Path(os.environ['GTN_RUN'])
cfg=json.loads((root/'config_frozen.json').read_text())
base=root/cfg['out_dir']
prep=base/'prepared'
inf=base/'influence/product'
meta=json.loads((prep/'labels.json').read_text())
nodes=meta['nodes']; products=meta['products']; years=meta['years']
n=len(nodes); p=len(products)
assert (n,p)==(234,5018) and years==list(range(1995,2025))
params={k:cfg[k] for k in ['damping','pagerank_tol','pagerank_max_iter']}
labels=pd.read_csv(inf/'tables/economy_labels.csv').set_index('econ_baci').label
side_names=['export','import']
metrics=['own_pr','layer_share']
annual=[]; audits=[]
with gzip.open('layer_correlations.csv.gz','wt',newline='') as stream:
    writer=csv.writer(stream)
    writer.writerow(['year','product','side','sample','n','rho_own_pr','rho_layer_share'])
    for year in years:
        raw=load_year(prep,year)
        totals=np.zeros((2,n))
        numer=np.zeros((2,3,n))
        for start in range(0,p,32):
            stop=min(start+32,p)
            path=inf/'checkpoints'/str(year)/f'{start:05d}_{stop:05d}.npz'
            with np.load(path,allow_pickle=False) as store: chunk=store['components']
            assert chunk.shape==(stop-start,n,6) and np.isfinite(chunk).all(),path
            for unit,row in enumerate(chunk,start):
                w=layer_matrix(raw,unit,n)
                for h,net in enumerate((w,w.T)):
                    strength=net.sum(axis=1)
                    np.testing.assert_allclose(strength,row[:,4+h],rtol=1e-11,atol=1e-10)
                    impact=row[:,h]
                    volume=strength.sum()
                    if volume==0:
                        assert not np.any(impact)
                        for sample,count in [('side_active',0),('all',n)]:
                            writer.writerow([year,products[unit],side_names[h],sample,count,np.nan,np.nan])
                        continue
                    pr=pagerank(net,params['damping'],params['pagerank_tol'],params['pagerank_max_iter'])
                    assert np.isfinite(pr).all() and np.isclose(pr.sum(),1)
                    share=strength/volume
                    for sample,mask in [('side_active',strength>0),('all',slice(None))]:
                        y=impact[mask]
                        writer.writerow([year,products[unit],side_names[h],sample,len(y),
                                         rho(y,pr[mask]),rho(y,share[mask])])
                    totals[h]+=strength
                    numer[h]+=strength*np.vstack((impact,pr,share))
        with np.load(inf/f'annual_{year}.npz',allow_pickle=False) as store: archived=store['scores']
        for h,side in enumerate(side_names):
            den=totals[h]
            weighted=np.divide(numer[h],den,out=np.zeros_like(numer[h]),where=den>0)
            frozen=archived[:,2*h]
            np.testing.assert_allclose(weighted[0],frozen,rtol=1e-9,atol=1e-13)
            audits.append([year,side,float(np.max(np.abs(weighted[0]-frozen)))])
            for j,code in enumerate(nodes):
                annual.append([year,side,code,labels.loc[int(code)],den[j],*weighted[:,j]])
        print('Verified',year,flush=True)
panel=pd.DataFrame(annual,columns=['year','side','econ_baci','label','side_trade','impact','own_pr','layer_share'])
for col in ['impact']+metrics:
    panel['rank_'+col]=panel.groupby(['year','side'])[col].rank(ascending=False,method='min')
panel.to_csv('economy_year.csv',index=False)
pd.DataFrame(audits,columns=['year','side','max_abs_error']).to_csv('archive_check.csv',index=False)
layers=pd.read_csv('layer_correlations.csv.gz')
summary=[]; agg=[]
for (year,side,sample),g in layers.groupby(['year','side','sample']):
    for metric in metrics:
        v=g['rho_'+metric].dropna()
        summary.append([year,side,sample,metric,len(g),len(v),v.quantile(.1),v.median(),v.quantile(.9)])
for (year,side),g in panel.groupby(['year','side']):
    g=g[g.side_trade>0]
    for metric in metrics: agg.append([year,side,metric,len(g),rho(g.impact.to_numpy(),g[metric].to_numpy())])
su=pd.DataFrame(summary,columns=['year','side','sample','benchmark','layers','defined','p10','median','p90'])
ag=pd.DataFrame(agg,columns=['year','side','benchmark','active_economies','rho'])
su.to_csv('annual_layer_summary.csv',index=False); ag.to_csv('annual_portfolio_summary.csv',index=False)
fig,axes=plt.subplots(2,2,figsize=(7.2,5.2),sharex=True,sharey=True,constrained_layout=True)
for col,side in enumerate(side_names):
    for metric,legend in zip(metrics,['Own PageRank','Layer trade share']):
        a=su[(su.side==side)&(su['sample']=='side_active')&(su.benchmark==metric)]
        b=ag[(ag.side==side)&(ag.benchmark==metric)]
        axes[0,col].plot(a.year,a['median'],label=legend)
        axes[1,col].plot(b.year,b.rho,label=legend)
    axes[0,col].set_title(side.capitalize())
    axes[1,col].set_xlabel('Year')
axes[0,0].set_ylabel('Within layers: median rho')
axes[1,0].set_ylabel('Portfolio scores: rho')
axes[0,0].legend(frameon=False,fontsize=8)
axes[0,0].set_ylim(-1.03,1.03)
fig.savefig('influence_benchmark.pdf')
Path('settings.json').write_text(json.dumps(dict(params=params,years=years,products=p,economies=n,
    primary_sample='positive own-side product trade',portfolio_weights='own-side product value / own-side total value',
    minimum_n_for_rho=3),indent=2))
out=Path('influence_benchmark_results.zip')
with ZipFile(out.with_suffix('.tmp'),'w',ZIP_DEFLATED) as z:
    for name in ['layer_correlations.csv.gz','annual_layer_summary.csv','annual_portfolio_summary.csv','economy_year.csv','archive_check.csv','settings.json','influence_benchmark.pdf']: z.write(name)
out.with_suffix('.tmp').replace(out)
print('RESULT:',out.resolve(),flush=True)
PY
