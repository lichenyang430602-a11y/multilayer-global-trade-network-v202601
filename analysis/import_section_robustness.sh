#!/bin/bash
#SBATCH --job-name=gtn_imp_sec
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=imp-sec-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p runs
cd "$(mktemp -d "runs/import_section_robustness_${SLURM_JOB_ID:-local}.XXXXXXXX")"
export GTN_RUN="${GTN_RUN:?Set GTN_RUN to the repository root}"
export PYTHONPATH="$GTN_RUN" MPLBACKEND=Agg MPLCONFIGDIR="$PWD/mpl_cache"
export OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OMP_NUM_THREADS=1
"${GTN_PYTHON:-python}" -u - <<'PY'
import json, os, itertools, platform
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from importlib.metadata import version
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import igraph as ig
import leidenalg
from scipy.sparse import csr_matrix, issparse
from sklearn.cluster import SpectralClustering
from sklearn.metrics import adjusted_rand_score as ari, normalized_mutual_info_score as nmi
from gtn.communities import spectral
from threadpoolctl import threadpool_limits

root=Path(os.environ['GTN_RUN'])
cfg=json.loads((root/'config_frozen.json').read_text())
base=root/cfg['out_dir']
com=base/'communities'
meta=json.loads((base/'prepared/labels.json').read_text())
products=list(meta['products'])
assert meta['years']==list(range(1995,2025)) and len(set(products))==len(products)==5018
assert cfg['k_chapter']==96 and cfg['k_section']==21 and cfg['seed']==0
def aligned(name):
    d=pd.read_csv(com/name,dtype={'product':str}).set_index('product',verify_integrity=True)
    assert set(d.index)==set(products)
    return d.loc[products]
labels=aligned('product_labels_import.csv')
bench=aligned('benchmark_labels_import.csv')
hs=labels.hs_section.to_numpy()
assert np.array_equal(hs,np.array(meta['sections'])[np.array(meta['section_of_chapter'])[meta['chapter_of_product']]])
ch=labels.new_chapter.to_numpy()
assert set(ch)==set(range(96))
archive={'hierarchy':labels.new_section.to_numpy(),'dense_direct':bench.spectral_at_leiden_k.to_numpy(),
         'leiden':bench.leiden.to_numpy()}
grid=sorted(set([8,12,16,21,28,len(set(archive['leiden']))]))
seeds=range(10)
table=pd.read_csv(com/'table1_recomputed.csv').query("side=='import' and level=='section'").iloc[0]
audit=[]
for key,col,target,target_k in [('hierarchy','spectral',.177,21),('dense_direct','spectral_at_leiden_k',.171,9),('leiden','leiden',.176,9)]:
    y=archive[key]
    score=ari(hs,y)
    audit.append(dict(method=key,printed=target,printed_k=target_k,observed_k=len(set(y)),from_labels=score,
                      from_frozen_table=table[col],matches_table=bool(np.isclose(score,table[col],atol=1e-10,rtol=0)),
                      matches_printed=(round(score,3)==target and len(set(y))==target_k)))
audit=pd.DataFrame(audit)
audit.to_csv('table1_audit.csv',index=False)
print(audit.to_string(index=False),flush=True)
print('AUDIT:',Path('table1_audit.csv').resolve(),flush=True)
if not (audit.matches_table & audit.matches_printed).all():
    raise ValueError('V202601 Table 1 mismatch')
S=np.load(com/'S_product_import.npy',mmap_mode='r')
H=np.load(com/'S_new_chapter_import.npy')
assert S.shape==(5018,5018) and H.shape==(96,96)
# Reconstruct the undirected union-kNN graph exactly as in frozen leiden_benchmark.
nn=cfg['leiden_knn']
adj_rows=[]
for start in range(0,len(S),128):
    x=S[start:start+128].copy()
    x[np.arange(len(x)),start+np.arange(len(x))]=-np.inf
    adj_rows.append(np.argpartition(-x,nn,axis=1)[:,:nn])
near=np.vstack(adj_rows)
i=np.repeat(np.arange(len(S)),nn); j=near.ravel()
edges=np.unique(np.column_stack((np.minimum(i,j),np.maximum(i,j))),axis=0)
i,j=edges.T
weights=np.asarray(S[i,j],float)
graph=ig.Graph(n=len(S),edges=edges.tolist(),directed=False)
graph.es['weight']=weights.tolist()
sparse=csr_matrix((np.r_[weights,weights],(np.r_[i,j],np.r_[j,i])),shape=S.shape)
sweep=pd.read_csv(com/'leiden_sweep_import.csv')
gamma=float(sweep.loc[sweep.selection_modularity.idxmax(),'resolution'])
settings=dict(years=[1995,2024],side='import',n_products=len(S),fixed_first_stage=96,
              hierarchy_k=grid,seeds=list(seeds),knn=nn,edges=len(edges),selected_gamma=gamma,
              spectral_n_init=cfg['spectral_n_init'],resolutions=cfg['leiden_resolutions'],
              python=platform.python_version(),packages={k:version(k) for k in ['scikit-learn','numpy','leidenalg','igraph','scipy','pandas']})
Path('settings.json').write_text(json.dumps(settings,indent=2))
runs=[]; partitions={}; comparisons=[]; members={}; groups=[]
def add(method,setting,seed,y):
    y=np.asarray(y)
    key=(method,str(setting),seed)
    partitions[key]=y
    uid=f'{method}_{setting}_s{seed}'
    members[uid]=y
    counts=np.unique(y,return_counts=True)[1]
    runs.append(dict(method=method,setting=str(setting),seed=seed,k=len(counts),ARI=ari(hs,y),NMI=nmi(hs,y),
                     largest_share=counts.max()/len(y),smallest_group=counts.min(),run=uid))
    for g,c in zip(*np.unique(y,return_counts=True)):
        groups.append((uid,g,c))
def compare(kind,a,b,seed,x,y):
    comparisons.append(dict(contrast=kind,left=a,right=b,seed=seed,k_left=len(set(x)),k_right=len(set(y)),
                            partition_ARI=ari(x,y),partition_NMI=nmi(x,y),HS_ARI_left=ari(hs,x),HS_ARI_right=ari(hs,y)))
def spec(matrix,k,seed):
    with threadpool_limits(limits=4):
        if issparse(matrix):
            n=matrix.shape[0]
            if matrix.shape!=(n,n) or not 1<=k<=n:
                raise ValueError('Invalid sparse affinity or cluster count')
            if k==1:
                return np.zeros(n,dtype=int)
            if k==n:
                return np.arange(n,dtype=int)
            return SpectralClustering(n_clusters=int(k),affinity='precomputed',
                random_state=seed,assign_labels='kmeans',
                n_init=cfg['spectral_n_init']).fit_predict(matrix)
        return spectral(matrix,int(k),seed,cfg['spectral_n_init'])
def leiden(res,seed):
    p=leidenalg.find_partition(graph,leidenalg.RBConfigurationVertexPartition,weights='weight',
                               resolution_parameter=res,seed=seed)
    return np.asarray(p.membership)
for seed in seeds:
    print('Seed',seed,flush=True)
    for k in grid:
        y=spec(H,k,seed)[ch]
        add('hierarchy',k,seed,y)
    for k in grid:
        if k!=21:
            compare('hierarchy_k_vs_21',k,21,seed,partitions['hierarchy',str(k),seed],partitions['hierarchy','21',seed])
    # Fixed gamma across seeds. Other gamma values are explored at seed zero.
    for res in (cfg['leiden_resolutions'] if seed==0 else [gamma]):
        res=float(res)
        ll=leiden(res,seed)
        add('leiden',res,seed,ll)
        if res==gamma: fixed=ll
    k=len(set(fixed))
    sp=spec(sparse,k,seed)
    add('sparse_direct',k,seed,sp)
    compare('algorithm_same_knn_same_k','spectral','Leiden',seed,sp,fixed)
    if seed==0:
        archive_k=len(set(archive['leiden']))
        for dk in sorted({21,k,archive_k}):
            dense=spec(S,dk,seed)
            add('dense_direct',dk,seed,dense)
            if dk in grid:
                compare('direct_vs_hierarchy_same_k','direct','hierarchy',seed,dense,partitions['hierarchy',str(dk),seed])
        compare('dense_vs_knn_spectral_same_k','dense','knn',seed,partitions['dense_direct',str(k),seed],sp)
        for name,new in [('hierarchy',partitions['hierarchy','21',0]),('leiden',fixed),
                         ('dense_direct',partitions['dense_direct',str(archive_k),0])]:
            compare('refit_vs_archive',name,'archive',seed,new,archive[name])
df=pd.DataFrame(runs)
df.to_csv('runs.csv',index=False)
pd.DataFrame(members,index=pd.Index(products,name='product')).assign(hs_section=hs).to_csv('memberships.csv')
pd.DataFrame(groups,columns=['run','group','products']).to_csv('group_sizes.csv',index=False)
comp=pd.DataFrame(comparisons)
comp.to_csv('contrasts.csv',index=False)
print(comp.query("contrast=='refit_vs_archive'").to_string(index=False))
pairs=[]
for (method,setting),g in df.groupby(['method','setting']):
    for s,t in itertools.combinations(g.seed,2):
        x,y=partitions[method,setting,s],partitions[method,setting,t]
        pairs.append(dict(method=method,setting=setting,seed_a=s,seed_b=t,k_a=len(set(x)),k_b=len(set(y)),
                          ARI=ari(x,y),NMI=nmi(x,y)))
pd.DataFrame(pairs).to_csv('seed_stability.csv',index=False)
fig,axes=plt.subplots(2,2,figsize=(8.6,6.4),constrained_layout=True)
h=df.query("method=='hierarchy'").copy()
h['target']=h.setting.astype(int)
for ax,col,title in zip(axes[0],['ARI','largest_share'],['(a) Agreement with official HS sections','(b) Largest community share']):
    g=h.groupby('target')[col]
    ax.fill_between(grid,g.min().to_numpy(),g.max().to_numpy(),alpha=.2)
    ax.plot(grid,g.median().to_numpy(),'o-')
    ax.set(title=title,xlabel='Second-stage spectral k',ylabel=col,xticks=grid)
m=comp.query("contrast=='algorithm_same_knn_same_k'")
ax=axes[1,0]
ax.plot(m.seed,m.HS_ARI_left,'o-',label='Spectral')
ax.plot(m.seed,m.HS_ARI_right,'s--',label='Leiden')
ax.set(title='(c) Same HS6 graph and matched k',xlabel='Seed',ylabel='ARI vs HS');ax.legend(frameon=False)
ax=axes[1,1]
st=pd.DataFrame(pairs)
series=[st[(st.method=='hierarchy')&(st.setting==str(k))].ARI for k in grid]
series.append(st[st.method=='leiden'].ARI)
ax.boxplot(series)
ax.set_xticks(range(1,len(series)+1),[str(k) for k in grid]+['Leiden'])
ax.set(title='(d) Agreement between seed pairs',xlabel='Second-stage k or fixed-resolution Leiden',ylabel='Partition ARI')
fig.savefig('section_robustness.pdf')
exports=list(Path(os.environ['GTN_RUN']).glob('runs/section_robustness_*/section_robustness_results.zip'))
assert len(exports)==1
with ZipFile(exports[0]) as ez:
    es=json.loads(ez.read('settings.json'))
    for field in ['years','n_products','fixed_first_stage','seeds','knn','spectral_n_init','resolutions']:
        assert es[field]==settings[field], field
    assert es['side']=='export' and settings['side']=='import'
    def ex(name,**kwargs):
        return pd.read_csv(ez.open(name+'.csv'),**kwargs)
    export_runs=ex('runs')
    export_pairs=ex('seed_stability')
    export_comp=ex('contrasts')
    em=ex('memberships',dtype={'product':str}).set_index('product',verify_integrity=True)
assert set(em.index)==set(products)
em=em.loc[products]
assert np.array_equal(em.hs_section,hs)
im=pd.DataFrame(members,index=products)
common=sorted(set(grid)&set(es["hierarchy_k"]))
summary=[]; detail=[]; cross=[]
for side,rd,ps,mem in [('export',export_runs,export_pairs,em),('import',df,pd.DataFrame(pairs),im)]:
    for k in common:
        g=rd[(rd.method=='hierarchy') & (rd.k==k)]
        stability=ps[(ps.method=='hierarchy') & (ps.setting.astype(float)==k)]
        assert len(g)==10 and len(stability)==45
        row=dict(side=side,k=k)
        for col,values in [('hs_ari',g.ARI),('hs_nmi',g.NMI),('largest_share',g.largest_share),
                           ('seed_pair_ari',stability.ARI),('seed_pair_nmi',stability.NMI)]:
            row.update({col+'_min':values.min(),col+'_median':values.median(),col+'_max':values.max()})
        summary.append(row)
    for seed in seeds:
        ct=pd.crosstab(hs,mem[f'hierarchy_21_s{seed}'].to_numpy())
        textile=ct.loc['XI']
        largest=ct.sum().max()
        for col in ct.columns[ct.sum()==largest]:
            counts=ct[col]
            detail.append(dict(side=side,seed=seed,largest_id=col,largest_products=largest,
                represented_sections=(counts>0).sum(),leading_sections='|'.join(counts.index[counts==counts.max()]),
                leading_share=counts.max()/largest,textile_destinations=(textile>0).sum(),
                textile_total=textile.sum(),textile_max_products=textile.max(),textile_max_share=textile.max()/textile.sum()))
for k in common:
    for seed in seeds:
        key=f'hierarchy_{k}_s{seed}'
        cross.append(dict(k=k,seed=seed,ARI=ari(em[key],im[key]),NMI=nmi(em[key],im[key])))
summary=pd.DataFrame(summary)
summary.to_csv('both_sides_hierarchy.csv',index=False)
pd.DataFrame(detail).to_csv('both_sides_section_examples.csv',index=False)
pd.DataFrame(cross).to_csv('export_import_partition_agreement.csv',index=False)
combined=pd.concat([export_comp.assign(side='export'),comp.assign(side='import')],ignore_index=True)
combined.to_csv('both_sides_contrasts.csv',index=False)
pd.concat([export_runs.assign(side='export'),df.assign(side='import')],ignore_index=True).to_csv('both_sides_runs.csv',index=False)
fig2,axs=plt.subplots(2,2,figsize=(8,6),constrained_layout=True)
for side,marker in [('export','o'),('import','s')]:
    g=summary[summary.side==side]
    for ax,metric,ylabel in zip(axs.flat,['hs_ari','seed_pair_ari','largest_share'],
                                 ['ARI vs official HS','ARI between seed pairs','Largest product share']):
        ax.plot(g.k,g[metric+'_median'],marker=marker,label=side)
        ax.fill_between(g.k.to_numpy(),g[metric+'_min'].to_numpy(),g[metric+'_max'].to_numpy(),alpha=.12)
        ax.set(xlabel='Second-stage k',ylabel=ylabel,xticks=common)
    b=combined[(combined.side==side)&(combined.contrast=='algorithm_same_knn_same_k')]
    axs[1,1].plot(b.seed,b.HS_ARI_right-b.HS_ARI_left,marker=marker,label=side)
axs[1,1].axhline(0,lw=.6,color='.4')
axs[1,1].set(xlabel='Seed (matched k within each side)',ylabel='HS ARI: Leiden minus spectral')
axs[0,0].legend(frameon=False)
fig2.savefig('export_import_comparison.pdf')
print(summary[summary.k==21].to_string(index=False),flush=True)

out=Path('import_section_robustness_results.zip')
with ZipFile(out.with_suffix('.tmp'),'w',ZIP_DEFLATED) as z:
    for f in sorted(Path('.').glob('*.csv')): z.write(f)
    z.write('export_import_comparison.pdf');z.write('settings.json');z.write('section_robustness.pdf')
out.with_suffix('.tmp').replace(out)
print('RESULT:',out.resolve(),flush=True)
PY
