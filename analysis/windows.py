from common import base, prep, cfg, meta, codes, n, years, finish
import os
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score as ari, normalized_mutual_info_score as nmi
from gtn.core import row_normalize, pairwise
from gtn.communities import aggregate_tensor, spectral
from gtn.data import load_year
import matplotlib.pyplot as plt

jobs=int(os.environ.get('SLURM_CPUS_PER_TASK',1))
com=base/'communities'
vol=np.load(prep/'product_year_volume.npy')
assert vol.shape==(30,5018)
keep=(vol[:15].sum(axis=0)>0)&(vol[15:].sum(axis=0)>0)
idx=np.flatnonzero(keep)
# Independently check activity using yearly prepared offsets.
annual = np.stack([np.diff(load_year(prep,int(y))['offsets'])>0 for y in years])
np.testing.assert_array_equal(annual,vol>0)
np.testing.assert_array_equal(idx,np.flatnonzero(annual[:15].any(0)&annual[15:].any(0)))
assert len(idx)>=4615
print('Common window products',len(idx))
positions=np.full(len(codes),-1)
positions[idx]=np.arange(len(idx))
labels={}
inputs={}
results=[]
stats=[]
samples=[]
for side in ('export','import'):
    arch=pd.read_csv(com/f'product_labels_{side}.csv',dtype={'product':str,'hs_chapter':str}).set_index('product').loc[codes]
    np.testing.assert_allclose(ari(arch.hs_section,arch.new_section),{'export':.1436748557198745,'import':.1768660935243274}[side],atol=1e-6)
    labels['archive',side]=(arch.new_chapter.to_numpy()[idx],arch.new_section.to_numpy()[idx])
    inputs[side]=arch
pd.DataFrame(dict(hs6=codes,early_value=vol[:15].sum(0),late_value=vol[15:].sum(0),
                  included=keep)).to_csv('product_coverage.csv',index=False)
for window,rows in [('full',np.arange(30)),('early',np.arange(15)),('late',np.arange(15,30))]:
    print('Pooling',window,flush=True)
    if window=='full':
        w=np.load(prep/'pooled_W.npy',mmap_mode='r')[idx]
    else:
        w=np.zeros((len(idx),n,n))
        for j in rows:
            d=load_year(prep,int(years[j]))
            product=positions[np.repeat(np.arange(len(codes)),np.diff(d['offsets']))]
            valid=product>=0
            np.add.at(w,(product[valid],d['src'][valid],d['dst'][valid]),d['v'][valid])
    np.testing.assert_allclose(w.sum(axis=(1,2)),vol[rows].sum(0)[idx],atol=1e-7,rtol=1e-10)
    for side in ('export','import'):
        def profiles(x):
            return row_normalize(x if side=='export' else x.transpose(0,2,1))
        print('Computing affinity',window,side,flush=True)
        if window=='full':
            s=np.load(com/f'S_product_{side}.npy',mmap_mode='r')[np.ix_(idx,idx)]
            probe=np.unique(np.linspace(0,len(idx)-1,12,dtype=int))
            np.testing.assert_allclose(s[np.ix_(probe,probe)],pairwise(profiles(w[probe])),atol=1e-10)
        else:
            s=pairwise(profiles(w),jobs=jobs)
        def fit(s,k):
            lab=spectral(s,k,cfg['seed'],cfg['spectral_n_init'])
            assert len(np.unique(lab))==k
            return lab
        ch=fit(s,96)
        del s
        sec=fit(pairwise(profiles(aggregate_tensor(w,ch,96)),jobs=jobs),21)[ch]
        labels[window,side]=(ch,sec)
        official=inputs[side].iloc[idx]
        samples.append(pd.DataFrame(dict(window=window,side=side,hs6=codes[idx],chapter=ch,community=sec)))
        sizes=np.bincount(sec)
        for largest in np.flatnonzero(sizes==sizes.max()):
            textiles=official.hs_chapter.astype(int).between(50,63).to_numpy()
            stats.append(dict(window=window,side=side,products=len(idx),section_ARI=ari(official.hs_section,sec),
                section_NMI=nmi(official.hs_section,sec),textiles=int(textiles.sum()),
                textile_destinations=len(np.unique(sec[textiles])),textile_largest_share=np.bincount(sec[textiles]).max()/textiles.sum(),
                largest_group=int(largest),largest_size=int(sizes.max()),
                sections_in_largest=len(set(official.hs_section.to_numpy()[sec==largest]))))
    del w
for side in ('export','import'):
    for left,right in [('early','late'),('early','full'),('late','full'),('archive','full')]:
        for stage,a,b in zip(('chapter','section'),labels[left,side],labels[right,side]):
            results.append(dict(side=side,left=left,right=right,stage=stage,products=len(idx),ARI=ari(a,b),NMI=nmi(a,b)))
            if keep.all() and left=='archive':
                assert ari(a,b)>1-1e-10
pd.concat(samples).to_csv('memberships.csv.gz',index=False)
pd.DataFrame(stats).to_csv('section_structure.csv',index=False)
r=pd.DataFrame(results);r.to_csv('partition_comparisons.csv',index=False)
fig,ax=plt.subplots(figsize=(5.5,3),layout='constrained')
r.query("stage=='section' and left!='archive'").assign(comparison=lambda t:t.left+' / '+t.right).pivot(
    index='comparison',columns='side',values='ARI').plot.bar(ax=ax,rot=0)
ax.set(xlabel='',ylabel='Adjusted Rand index')
fig.savefig('window_comparison.pdf')
finish('community_window_results.zip')
