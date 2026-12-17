from common import prep, meta, base, codes, years, n, finish
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

parts = []
for start in range(0,len(codes),32):
    end = min(start+32,len(codes))
    blocks = []
    for year in years:
        with np.load(base/'influence/product/checkpoints'/str(year)/f'{start:05d}_{end:05d}.npz') as z:
            blocks.append(z['components'][:,:,2:6])
    a = np.asarray(blocks)
    assert a.shape == (30,end-start,n,4)
    d, volume = a[1:,:,:,:2], a[:,:,:,2:]
    assert np.isfinite(volume).all() and (volume>=0).all()
    assert np.isfinite(d).all() and (d>=0).all() and (d<=1).all()
    act = volume>0
    core = act.all(axis=(0,3))
    old,new = act[:-1],act[1:]
    valid = old.any(axis=2) & new.any(axis=2)
    assert (valid[:,:,0]==valid[:,:,1]).all()
    enter,leave,both = ~old & new,old & ~new,old & new
    np.testing.assert_allclose(d[enter|leave],2**-.5,rtol=0,atol=1e-11)
    assert (d[~(old|new)]==0).all()
    iy, ip = np.where(valid[:,:,0])
    for h,side in enumerate(('export','import')):
        def selected(x):
            return x[iy,ip,h]
        total = selected(d.mean(axis=2))
        arrival = selected(enter.sum(axis=2))*2**-.5/n
        exit_dist = selected(leave.sum(axis=2))*2**-.5/n
        partner = selected((d*both).mean(axis=2))
        np.testing.assert_allclose(total,arrival+exit_dist+partner,rtol=0,atol=1e-11)
        k = core.sum(axis=1)[ip]
        core_sum = selected((d*core[None,:,:,None]).sum(axis=2))
        core_dist = np.divide(core_sum,k,out=np.full_like(total,np.nan),where=k>0)
        parts.append(pd.DataFrame(dict(year=years[iy+1],hs6=codes[start:end][ip],side=side,
            entering=selected(enter.sum(axis=2)),exiting=selected(leave.sum(axis=2)),
            jointly_active=selected(both.sum(axis=2)),persistent_rows=k,total=total,
            entry_distance=arrival,exit_distance=exit_dist,turnover=arrival+exit_dist,
            partner=partner,persistent_distance=core_dist)))
data = pd.concat(parts,ignore_index=True)
data['turnover_share'] = data.turnover/data.total.where(data.total>0)
data.to_csv('product_year_side.csv.gz',index=False)
wide = data.pivot(index=['hs6','year'],columns='side',values=['total','partner','turnover','persistent_distance'])
gap = pd.DataFrame({c:wide[c]['export']-wide[c]['import'] for c in wide.columns.levels[0]})
np.testing.assert_allclose(gap.total,gap.partner+gap.turnover,atol=2e-11,rtol=0)
matched = gap.persistent_distance.notna()
assert (len(gap),(gap.total>1e-12).sum(),matched.sum(),(gap.total[matched]>1e-12).sum(),
        (gap.persistent_distance[matched]>1e-12).sum())==(141803,31605,130877,28426,122423)
gap.to_csv('import_minus_export_similarity_gap.csv.gz')
groups = list(data.groupby(['year','side']))
summary = []
for (year,side),g in groups+[(('all',s),v) for s,v in data.groupby('side')]:
    summary.append(dict(year=year,side=side,comparisons=len(g),positive=int((g.total>0).sum()),
        median_turnover_share=g.turnover_share.median(),pooled_turnover_share=g.turnover.sum()/g.total.sum(),
        mean_turnover=g.turnover.mean(),mean_partner=g.partner.mean()))
s = pd.DataFrame(summary)
s.to_csv('summary.csv',index=False)
fig,ax=plt.subplots(figsize=(6,3),layout='constrained')
for side,g in s[s.year!='all'].groupby('side'):
    ax.plot(g.year.astype(int),100*g.median_turnover_share,label=side.capitalize())
ax.set(xlabel='End year',ylabel='Median share of distance from\nentry and exit (%)')
ax.legend();fig.savefig('turnover.pdf')
# Rebuild the aggregate, chapter and section rows used in the published time series.
from gtn.data import load_year, chapter_tensor
from gtn.core import row_distances, row_normalize
levels = [('aggregate','all')]+[('chapter',c) for c in meta['chapters']]+[('section',c) for c in meta['sections']]
ref = pd.read_csv(base/'temporal/temporal_series.csv',dtype={'code':str}).set_index(['level','code','side','year'])
coarse = []
previous = None
for year in years:
    ch = chapter_tensor(load_year(prep,int(year)),meta)
    sec = np.zeros((len(meta['sections']),n,n))
    for c,h in enumerate(meta['section_of_chapter']):
        sec[h] += ch[c]
    current = np.concatenate((ch.sum(axis=0)[None],ch,sec))
    if previous is not None:
        for j,(level,code) in enumerate(levels):
            for side in ('export','import'):
                a,b = previous[j],current[j]
                if side=='import':
                    a,b = a.T,b.T
                old,new = a.sum(1)>0,b.sum(1)>0
                d = row_distances(row_normalize(a),row_normalize(b))
                entry = np.count_nonzero(~old & new)*2**-.5/n
                exit_dist = np.count_nonzero(old & ~new)*2**-.5/n
                partner = d[old & new].sum()/n
                archived = ref.at[(level,str(code),side,int(year)),'yoy']
                np.testing.assert_allclose(entry+exit_dist+partner,1-archived,atol=1e-11,rtol=0)
                coarse.append((level,code,side,year,entry,exit_dist,partner,1-archived))
    previous=current
pd.DataFrame(coarse,columns=['level','code','side','year','entry_distance','exit_distance',
                             'partner','archive_distance']).to_csv('aggregate_section_chapter.csv',index=False)
finish('temporal_decomposition_results.zip')
