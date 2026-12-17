from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parent)
import pandas as pd,numpy as np
from sklearn.metrics import adjusted_rand_score as ari
from itertools import combinations
read=lambda f: pd.read_csv('input/'+f+'.csv',dtype={'product':str,'hs_chapter':str})
def test(x,y,blocks=None):
 x=np.unique(x,return_inverse=True)[1];y=np.unique(y,return_inverse=True)[1];k=max(y)+1
 u=x*k
 def pairs(v): return (v@(v-1))/2
 def cell(a):return pairs(np.bincount(u+a,minlength=0))
 ab=pairs(np.bincount(x));ac=pairs(np.bincount(y));tot=len(x)*(len(x)-1)/2
 def score(a):
  b=ac if blocks is None else pairs(np.bincount(a))
  chance=ab*b/tot
  return (cell(a)-chance)/((ab+b)/2-chance)
 obs=score(y); assert np.isclose(obs,ari(x,y))
 gen=np.random.default_rng(2010)
 if blocks is not None:
  _,ix,inv=np.unique(blocks,return_index=True,return_inverse=True)
  sect=y[ix];assert np.array_equal(sect[inv],y)
 null=np.array([score(gen.permutation(y) if blocks is None else gen.permutation(sect)[inv]) for _ in range(9999)])
 exceed=int(sum(null>=obs-1e-12))
 return dict(ARI=obs,null_median=np.median(null),null_p95=np.quantile(null,.95),exceedances=exceed,B=len(null),p=(1+exceed)/(1+len(null)))
sections='I II III IV V VI VII VIII IX X XI XII XIII XIV XV XVI XVII XVIII XIX XX XXI'.split()
records=[]
table=read("table1_final")
for side in ['export','import']:
 d=read('product_labels_'+side).merge(read('benchmark_labels_'+side),on='product',validate='one_to_one')
 assert len(d)==5018 and d.new_chapter.nunique()==96 and d.leiden.nunique()==d.spectral_at_leiden_k.nunique()==9
 for level in ['chapter','section']:
  x=d['hs_'+level]
  r=table.query('side==@side and level==@level').iloc[0]
  np.testing.assert_allclose([ari(x,d['new_'+level]),ari(x,d.leiden),ari(x,d.spectral_at_leiden_k)],r[['spectral','leiden','spectral_at_leiden_k']].astype(float),atol=1e-12,rtol=0)
 for name,block in [('product',None),('merge',d.new_chapter)]:
  records.append(dict(side=side,null=name,**test(d.hs_section,d.new_section,block)))
 ct=pd.crosstab(d.hs_section,d.new_section).loc[sections]
 ct=ct[sorted(ct.columns,key=lambda j:(-ct[j].sum(),j))]
 ct.columns=range(1,22)
 print(side,(ct>0).sum().sum(),ct.loc['XI'].nlargest(4),ct[1].nlargest(3))
 ct.to_csv(side+'_counts.csv')
 x=d[['hs_chapter','hs_section','new_chapter','new_section','leiden','spectral_at_leiden_k']].copy()
 x.columns=['HC','HS','SC','SS','L','D']
 m=pd.DataFrame([[ari(x[i],x[j]) for j in x] for i in x],index=x.columns,columns=x.columns)
 m.to_csv(side+'_matrix.csv')
pd.DataFrame(records).to_csv('permutations.csv',index=False)
print(pd.DataFrame(records).to_string(index=False))
g=read('both_sides_contrasts').query('contrast=="algorithm_same_knn_same_k"')
print(g.groupby('side')[['HS_ARI_left','HS_ARI_right','k_left']].agg(['min','max']))
print((g.HS_ARI_left<g.HS_ARI_right).groupby(g.side).sum())
print(read('both_sides_section_examples').groupby('side')[['textile_destinations','represented_sections']].agg(['min','max']))
print(read('export_import_partition_agreement').query('k==21').ARI.median())
print(read('both_sides_hierarchy').query('k in [8,21]')[['side','k','seed_pair_ari_median']])

import json, os
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path as MPath
from matplotlib.text import Text

d=read('product_labels_export')
assert d['product'].str.fullmatch(r'\d{6}').all() and len(d)==5018
sections='I II III IV V VI VII VIII IX X XI XII XIII XIV XV XVI XVII XVIII XIX XX XXI'.split()
ct=pd.crosstab(d.hs_section,d.new_section)
assert set(ct.index)==set(sections) and ct.shape==(21,21)
ct=ct.loc[sections]
# Community identifiers follow descending size, breaking ties by frozen numeric ID.
original=sorted(ct.columns,key=lambda j:(-ct[j].sum(),j))
ct=ct[original]
ct.columns=['C'+str(j+1) for j in range(21)]
n=ct.to_numpy()
assert n.sum()==5018 and (n>0).sum()==137
assert ct.sum(axis=1).idxmax()=='XI' and ct.loc['XI'].sum()==809 and ct.C1.sum()==1098
assert ct.loc['XI',['C6','C7','C8']].tolist()==[203,195,132] and ct.loc['XVI','C1']==387
ct.to_csv('figure7_counts.csv',index_label='official_section')
pd.DataFrame({'community':ct.columns,'frozen_id':original,'products':n.sum(axis=0)}).to_csv('figure7_community_ids.csv',index=False)
ink='#243540'
colors=['#396494','#bf6947','#5d8b40','#9265a2','#ba8934','#408e93','#9f576a','#7076a7','#7d8541','#c27486','#48837a','#996b44','#68768a','#a34e45','#667844','#6772ae','#b28555','#6a517d','#398aaf','#978347','#5c858e']
# A Matplotlib point is 1/72 inch; a TeX point is 1/72.27 inch.
fs=7*72/72.27
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':fs,'axes.labelsize':fs,
                     'xtick.labelsize':fs,'ytick.labelsize':fs,'pdf.fonttype':42,
                     'savefig.bbox':None,'text.color':ink})
fig=plt.figure(figsize=(145/25.4,6.25))
ax=fig.add_axes([.066,.095,.454,.812])
gap=134
def offsets(sizes):
    return np.r_[0,np.cumsum(sizes+gap)[:-1]].astype(float)
order=sorted(range(21),key=lambda j:np.average(np.arange(21),weights=n[:,j]))
def cost(j,k):
    return n[:,j]@(np.cumsum(n[:,k])-n[:,k])
while True:
    swaps=0
    for pos in range(20):
        j,k=order[pos:pos+2]
        if cost(j,k)>cost(k,j):
            order[pos:pos+2]=[k,j]
            swaps+=1
    if swaps==0: break
left=offsets(n.sum(axis=1))
right=np.zeros(21);right[order]=offsets(n.sum(axis=0)[order])
end=right.copy()
top=(n>0)&(n>=np.sort(n,axis=1)[:,-2,None])
for i in range(21):
    y=left[i]
    for j in order:
        v=n[i,j]
        if v==0: continue
        z=end[j]
        path=MPath([(0,y),(.46,y),(.54,z),(1,z),(1,z+v),(.54,z+v),(.46,y+v),(0,y+v),(0,y)],
                   [1,4,4,4,2,4,4,4,79])
        high=top[i,j]
        ax.add_patch(PathPatch(path,facecolor=colors[j] if high else '#a9b0b5',edgecolor='none',
                               alpha=.75 if high else .19,zorder=2 if high else 1))
        y+=v
        end[j]+=v
    assert y-left[i]==n[i].sum()
assert np.array_equal(end-right,n.sum(axis=0))
for i in range(21):
    for x,y,v,col,lab,align in [(0,left[i],n[i].sum(),ink,sections[i],'right'),
                                (1,right[i],n[:,i].sum(),colors[i],ct.columns[i],'left')]:
        ax.add_patch(Rectangle((x-.015 if x==0 else x,y),.015,v,color=col,lw=0,zorder=3))
        ax.text(x+(-.03 if x==0 else .03),y+v/2,lab,ha=align,va='center')
ax.set(xlim=(-.02,1.03),ylim=(5018+20*gap+12,-12));ax.axis('off')
fig.text(.014,.971,'(a)  Section–community correspondence',weight='bold')
fig.text(.012,.927,'HS section')
fig.text(.47,.927,'Community')
def bars(rect,series,fill):
    sub=fig.add_axes(rect)
    v=series[series>0].sort_values(ascending=False,kind='stable')
    pos=np.arange(len(v))
    sub.barh(pos,v,color=[fill(k) for k in v.index],height=.62)
    sub.set_yticks(pos,labels=v.index)
    sub.set(xlim=(0,475),ylim=(len(v)-.45,-.55),xticks=[0,100,200,300,400])
    sub.grid(axis='x',color='#dce2e4',lw=.45);sub.set_axisbelow(True)
    sub.tick_params(length=0,pad=2)
    for spine in sub.spines.values():spine.set_visible(False)
    for y,num in enumerate(v):sub.text(num+5,y,str(num),va='center')
fig.text(.626,.971,'(b)  Destinations of textiles',weight='bold')
fig.text(.626,.932,'Section XI · 809 products')
bars([.724,.643,.259,.264],ct.loc['XI'],lambda k:colors[ct.columns.get_loc(k)])
fig.text(.626,.56,'(c)  Composition of C1',weight='bold')
fig.text(.626,.522,'C1 · 1,098 products')
bars([.724,.095,.259,.404],ct.C1,lambda k:colors[0])
fig.text(.821,.041,'HS6 products',ha='center')
fig.text(.014,.045,'Colour: two largest destinations per section')
fig.canvas.draw()
for t in fig.findobj(Text):
    if t.get_visible() and t.get_text():
        assert abs(t.get_fontsize()-fs)<1e-6
fig.savefig('GTN_Figure7_V202601.pdf')
def emit(name,rows):
 Path(name+'.tex').write_text(''.join(' & '.join(map(str,r))+r' \\'+ '\n' for r in rows))
emit('main_table1',[(r.side.capitalize(),r.level.capitalize(),f'{r.spectral:.3f}',f'{r.leiden:.3f} ($k={r.leiden_k}$)',f'{r.spectral_at_leiden_k:.3f}',f'{r.random_p95:.4f}') for r in table.itertuples()])
emit('si_table2',[(a['side'].capitalize(),f"{a['ARI']:.5f}",f"{a['null_p95']:.5f}",f"{b['null_p95']:.5f}",f"{b['p']:.4f}") for a,b in zip(records[::2],records[1::2])])
for j,side in enumerate(['export','import']):
 for l,key in enumerate(['counts','matrix']):
  mat=pd.read_csv(side+'_'+key+'.csv',index_col=0)
  emit('si_table'+str(3+2*j+l),[[i]+[f'{a:.3f}' if l else str(int(a)) for a in row] for i,row in mat.iterrows()])
years=dict(early='1995--2009',late='2010--2024',full='1995--2024')
emit('si_table7',[(r.side,years[r.window],r.textile_destinations,f'{r.textile_largest_share:.3f}',r.sections_in_largest) for r in read('section_structure').itertuples()])
import plot_style as st
def revisions():
    OUT=Path('.')
    plt.rcParams.update(st.typography())
    def read(name):return pd.read_csv(Path('input')/Path(name).name,float_precision='round_trip')
    r=read('community_window/partition_comparisons.csv')
    fig,ax=plt.subplots(figsize=(st.WIDTH,3),layout='constrained')
    r.query("stage=='section' and left!='archive'").assign(comparison=lambda t:t.left+' / '+t.right).pivot(
        index='comparison',columns='side',values='ARI').plot.bar(ax=ax,rot=0)
    ax.set(xlabel='',ylabel='Adjusted Rand index')
    ax.legend(loc='upper left',bbox_to_anchor=(1.01,1),frameon=False)
    st.check_type(fig); fig.savefig(OUT/'GTN_SI13_V202601.pdf')

    summary=read('import_section_robustness/both_sides_hierarchy.csv')
    combined=read('import_section_robustness/both_sides_contrasts.csv')
    common=[8,9,12,16,21,28]
    fig2,axs=plt.subplots(2,2,figsize=(st.WIDTH,6),constrained_layout=True)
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
    st.check_type(fig2); fig2.savefig(OUT/'GTN_SI11_V202601.pdf')

    t=read('threshold_sensitivity.csv')
    fig,ax=plt.subplots(figsize=(st.WIDTH,2.7))
    for side,g in t.groupby('side'): ax.plot(100*g.kept_fraction,g.ari_sparse_vs_full,'o-' if side=='export' else 's-',color='#1f77b4' if side=='export' else '#ff7f0e',label=side.capitalize())
    ax.set_xticks(sorted(100*t.kept_fraction.unique())); ax.set_xlabel('Similarity edges retained (%)'); ax.set_ylabel('ARI: sparse vs full-affinity clustering')
    ax.legend(); ax.grid(alpha=.2); fig.tight_layout(); st.check_type(fig);fig.savefig('GTN_SI12_V202601.pdf')
revisions()
w=pd.read_csv('input/windows.csv.gz',dtype={'hs6':str})
for side in ['export','import']:
 d=read('product_labels_'+side).set_index('product')
 for level,k in [('chapter',96),('section',21)]:
  rng=np.random.RandomState(0)
  val=np.percentile([ari(d['hs_'+level],rng.randint(0,k,size=len(d))) for i in range(100)],95)
  assert abs(val-table.query('side==@side and level==@level').iloc[0].random_p95)<1e-12
 q=w.query('side==@side').pivot(index='hs6',columns='window',values='community')
 assert len(q)==4949 and q.notna().all().all()
 q['archive']=d.new_section.loc[q.index]
 for a in read('partition_comparisons').query('side==@side and stage=="section"').itertuples():
  assert abs(ari(q[a.left],q[a.right])-a.ARI)<1e-12
 for a in read('section_structure').query('side==@side').itertuples():
  ct=pd.crosstab(d.hs_section.loc[q.index],q[a.window])
  assert ct.loc['XI'].sum()==808 and (ct.loc['XI']>0).sum()==a.textile_destinations and (ct[ct.sum().idxmax()]>0).sum()==a.sections_in_largest
  assert abs(ct.loc['XI'].max()/808-a.textile_largest_share)<1e-12
