import os,io,hashlib,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
data=Path('outputs/V202601/temporal/temporal_series.csv').read_bytes()
df=pd.read_csv(io.BytesIO(data),dtype={'code':str},float_precision='round_trip')
df=df[df.level=='chapter']
codes=[f'{i:02d}' for i in range(1,98) if i!=77]
assert set(df.code)==set(codes) and len(df)==5760
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':7.5,'axes.linewidth':.6,'pdf.fonttype':42})
fig,axs=plt.subplots(2,1,figsize=(145/25.4,3.78),dpi=180,sharex=True,sharey=True)
fig.subplots_adjust(left=.09,right=.978,bottom=.124,top=.873,hspace=.235)
blue,red,grey='#1654bd','#c72929','#dfdfdf'
handles=[Line2D([],[],color=blue,lw=1.1,label='Median'),Line2D([],[],color=red,lw=1.1,label='Mean'),Patch(facecolor=grey,edgecolor='#555555',linewidth=.5,label='Interquartile range'),Line2D([],[],color='black',marker='|',lw=.55,markersize=4,label='Minimum–maximum')]
fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.995),ncol=4,numpoints=2,frameon=False,fontsize=7.1,handlelength=1.95,columnspacing=1.6,borderaxespad=0,handletextpad=.5)
rows=[]
for ax,side in zip(axs,['export','import']):
    a=df[df.side==side].pivot(index='year',columns='code',values='yoy').loc[:,codes]
    assert list(a.index)==list(range(1995,2025)) and a.iloc[0].isna().all()
    a=a.iloc[1:].to_numpy()
    assert a.shape==(29,96) and np.isfinite(a).all() and .33<a.min()<a.max()<.90
    print(side,a.shape,a.min(),a.max())
    pos=np.arange(96)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#d9d9d9',lw=.4)
    ax.set(xlim=(-.8,95.8),ylim=(.33,.90),yticks=np.arange(.4,.91,.1),ylabel='Similarity')
    ax.set_title(side.title(),fontsize=8,pad=3)
    ax.tick_params(axis='y',length=2.3,pad=2,width=.5,labelsize=7)
    marked=[codes.index(f'{q:02d}') for q in [1,*range(5,96,5),97]]
    ax.set_xticks(marked)
    ax.set_xticks([j for j in pos if j not in marked],minor=True)
    ax.grid(axis='x',which='major',color='#eeeeee',lw=.36)
    ax.tick_params(axis='x',which='minor',length=1.25,width=.3,color='#777777')
    ax.tick_params(axis='x',length=3.3,width=.55,labelbottom=False)
    for j,code in enumerate(codes):
        v=a[:,j]
        lo,q1,med,q3,hi=np.percentile(v,[0,25,50,75,100])
        mean=np.mean(v)
        rows.append([side,code,len(v),lo,q1,med,mean,q3,hi])
        ax.vlines(j,lo,hi,color='#161616',lw=.45)
        ax.hlines([lo,hi],j-.18,j+.18,color='#161616',lw=.45)
        ax.add_patch(mpl.patches.Rectangle((j-.35,q1),.70,q3-q1,facecolor=grey,edgecolor='#444444',lw=.4,zorder=3))
        # Give each statistic its own half so nearly equal values remain visible.
        ax.hlines(med,j-.36,j,color=blue,lw=.95,zorder=4)
        ax.hlines(mean,j,j+.36,color=red,lw=.95,zorder=4)
labs=[]
for j in marked:
    c=codes[j]
    dx={'95':-1.7,'97':1.7}.get(c,0)
    labs.append(axs[1].annotate(c,(j,0),xycoords=('data','axes fraction'),xytext=(dx,-5),textcoords='offset points',ha='center',va='top',fontsize=7.25,annotation_clip=False))
assert [l.get_text() for l in labs]==['01']+[f'{i:02d}' for i in range(5,96,5)]+['97']
fig.text(.534,.012,'Official HS chapter',ha='center',va='bottom')
fig.canvas.draw()
boxes=[l.get_window_extent(fig.canvas.get_renderer()) for l in labs]
assert not any(b.overlaps(q) for i,b in enumerate(boxes) for q in boxes[:i])
assert len(rows)==192 and sum(t[2] for t in rows)==5568
pd.DataFrame(rows,columns=['side','chapter','n','min','q25','median','mean','q75','max']).to_csv('S07_summary.csv',index=False)
Path('GTNfig').mkdir(exist_ok=True)
fig.savefig('GTNfig/S07.pdf',metadata={'CreationDate':None})
fig.savefig('S07.png',dpi=320)
