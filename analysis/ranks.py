import os, sys, hashlib, json, math, itertools, io
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np, pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.text import Text
if not __debug__: raise RuntimeError("Assertions required")
focus=dict(CHN=156, USA=842, GBR=826, JPN=392, DEU=276, FRA=251,ITA=380, ESP=724, NLD=528)
d=pd.read_csv('outputs/V202601/influence/product/tables/annual_scores_long.csv',float_precision='round_trip')
data=d[d.econ_baci.isin(focus.values()) & d.side.isin(['export','import']) & d.metric.isin(['baseline','shocked'])].dropna(subset=['rank']).copy()
data['economy']=data.econ_baci.map({v:k for k,v in focus.items()})
assert len(data)==9*2*59
class st:
 WIDTH=145/25.4
 @staticmethod
 def typography():
  return {**{k:7*72/72.27 for k in ('font.size','axes.labelsize','axes.titlesize','xtick.labelsize','ytick.labelsize','legend.fontsize','legend.title_fontsize','figure.titlesize','figure.labelsize')},'font.family':'DejaVu Sans','pdf.fonttype':42,'savefig.bbox':None}
 @staticmethod
 def check_type(fig):
  fig.canvas.draw()
  assert all(abs(t.get_fontsize()-7*72/72.27)<1e-5 for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip())
os.environ['SOURCE_DATE_EPOCH']='1704067200'
fs=7*72/72.27
mpl.rcParams.update({'font.size':fs,'axes.titlesize':fs,'axes.labelsize':fs,
                     'xtick.labelsize':fs,'ytick.labelsize':fs,'legend.fontsize':fs,
                     'pdf.fonttype':42,'savefig.bbox':None})
fig, axes = plt.subplots(3,3,figsize=(145/25.4,5.1),sharex=True,sharey=True)
fig.subplots_adjust(left=.115,right=.975,bottom=.09,top=.86,wspace=.16,hspace=.30)
bottom = max(75, int(np.ceil(data['rank'].max()/15)*15))
zoom = dict(CHN=(1,10),USA=(1,10),GBR=(1,20),DEU=(1,10),FRA=(1,20),NLD=(1,20))
for ax, country in zip(axes.flat, focus):
    small = None
    if country in zoom:
        small = ax.inset_axes([.335,.145,.63,.31])
        low, high = zoom[country]
        small.set_ylim(high+.3,low-.3)
        small.set_xlim(1994,2025)
        small.set_yticks([low, high])
        small.set_xticks([1995,2024])
        left,right=small.get_xticklabels()
        left.set_ha('left')
        right.set_ha('right')
        small.tick_params(length=1.5,pad=1,labelsize=fs)
    for (side,metric), g in data[data.economy.eq(country)].groupby(['side','metric'],sort=False):
        style = dict(color='#d67518' if side=='export' else '#2878ae',
                     linestyle='-' if metric=='baseline' else '--')
        label = side.capitalize()+' '+('baseline' if metric=='baseline' else 'shock-modulated')
        ax.plot(g.year,g['rank'],label=label,lw=.9,**style)
        if small is not None:
            small.plot(g.year,g['rank'],lw=.65,**style)
    ax.set_title(country,pad=3)
    ax.set_xlim(1994,2025)
    ax.set_ylim(bottom+1,.5)
    ax.set_yticks([1,*range(15,bottom+1,15)])
    ax.set_xticks([1995,2010,2024])
    ax.grid(alpha=.18)
    ax.tick_params(length=2,pad=2)
for ax in axes[:,0]:
    ax.set_ylabel('Rank (1 = top)')
for ax in axes[-1]:
    ax.set_xlabel('Year')
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',
           bbox_to_anchor=(.54,.995),ncol=2,frameon=False)
fig.canvas.draw()
sizes = [t.get_fontsize() for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
assert all(abs(v-fs)<1e-6 for v in sizes)
fig.savefig('figure9_ranks_7pt.pdf',bbox_inches=None)

plt.close(fig)
plt.close('all')
p=d.query('year==2024 and metric=="shocked" and side in ["export","import"]').pivot(index='label',columns='side',values='score')
assert len(p)==234 and p.notna().all().all()
q=p.loc[list(focus)]
fig,(ax,zoom)=plt.subplots(1,2,figsize=(145/25.4,3.42),layout='constrained')
for g in (ax,zoom):
 g.scatter(p.export,p['import'],s=9,color='#9ecae1',alpha=.65,edgecolors='none')
 g.scatter(q.export,q['import'],s=19,color='#d99a24',edgecolors='black',linewidths=.45)
 g.set(xlabel='Export shocked influence',xlim=(0,None),ylim=(0,None))
 g.ticklabel_format(axis='both',style='sci',scilimits=(0,0))
 g.grid(alpha=.18)
ax.set_ylabel('Import shocked influence')
ax.set_title('2024',pad=16)
zoom.set_title('Detail',pad=16)
zoom.set(xlim=(0,1.26*q.export.max()),ylim=(0,1.20*q['import'].max()))
ax.add_patch(plt.Rectangle((0,0),zoom.get_xlim()[1],zoom.get_ylim()[1],fill=False,ls='--',lw=.6,color='#657a8b'))
offsets={'CHN':(-17,8),'DEU':(7,-6),'USA':(4,5),'FRA':(5,-6),'NLD':(6,8),'ITA':(-18,6),'GBR':(6,-10),'ESP':(7,-7),'JPN':(-10,-12)}
for key,v in q.iterrows():
 if key in ['NLD','GBR']:continue
 zoom.annotate(key,tuple(v[['export','import']]),xytext=offsets[key],textcoords='offset points',arrowprops=dict(arrowstyle='-',lw=.45,color='#647587',shrinkB=2.7))
# Use true coordinates, with an additional close-up of the two adjacent points.
pair=q.loc[['GBR','NLD']]
x0,x1=5.02,5.52
y0,y1=3.29,3.65
tiny=zoom.inset_axes([.60,.16,.36,.25])
tiny.set(xlim=(x0,x1),ylim=(y0,y1),xticks=[],yticks=[])
tiny.scatter(p.export*1e5,p['import']*1e5,s=9,color='#9ecae1')
for k,row in pair.iterrows():
 x,y=row[['export','import']]*1e5
 assert x0<x<x1 and y0<y<y1
 tiny.scatter(x,y,s=19,color='#d99a24',edgecolors='black',linewidths=.45)
 tiny.annotate(k,(x,y),xytext=(0,4) if k=="GBR" else (0,-4),ha="center",va='bottom' if k=='GBR' else 'top',textcoords='offset points')
zoom.add_patch(plt.Rectangle((5.02e-5,3.29e-5),.50e-5,.36e-5,fill=False,lw=.55,color='#485867'))
zoom.annotate('',xy=(.60,.41),xycoords='axes fraction',xytext=(5.52e-5,3.59e-5),textcoords='data',arrowprops=dict(arrowstyle='-',lw=.6,color='#485867',shrinkA=0,shrinkB=0))
st.check_type(fig)
fig.savefig('S23.pdf')
plt.close(fig)
