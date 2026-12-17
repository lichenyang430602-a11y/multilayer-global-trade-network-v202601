import hashlib,os,sys,io,base64,csv
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
sys.path.insert(0,os.environ['SRC'])
import plot_style as st
src=Path(os.environ['SRC'])
f=src/'outputs/V202601/temporal/temporal_series.csv'
data=f.read_bytes()
df=pd.read_csv(io.BytesIO(data),dtype={'code':str})
g=df[(df.level=='aggregate')&(df.code=='all')].sort_values(['side','year'])
assert len(g)==60
g.to_csv('M04_series.csv',index=False)
def draw_m04(df):
    fig,axes=plt.subplots(1,3,sharex=True,sharey=True,figsize=(st.WIDTH,2.22))
    fig.subplots_adjust(left=.102,right=.976,top=.86,bottom=.265,wspace=.15)
    for ax,ref,title in zip(axes,('yoy','initial','pooled'),
            (r'$t$ vs $t-1$',r'$t$ vs $t_0=1995$',r'$t$ vs $\overline{P}$')):
        for side,col in [('export',st.EXPORT),('import',st.IMPORT)]:
            a=df[(df.level=='aggregate')&(df.code=='all')&(df.side==side)].sort_values('year')
            x=a.year.to_numpy()
            y=a[ref].to_numpy()
            assert np.array_equal(x,np.arange(1995,2025))
            assert np.array_equal(np.isfinite(y),x>=(1995 if ref=='pooled' else 1996))
            assert np.nanmin(y)>.35 and np.nanmax(y)<.86
            ax.plot(x,y,color=col,label=side.capitalize(),lw=st.LINEWIDTH,marker='o',ms=1.65,mew=0)
        ax.set_title(title,pad=5)
        ax.set_xlabel('Year',labelpad=2)
        ax.set_xticks([1995,2005,2015,2024])
        ax.set_yticks([.4,.5,.6,.7,.8])
        ax.set(xlim=(1994,2025),ylim=(.35,.86))
        ax.grid(alpha=.23,lw=.5)
        ax.tick_params(length=2.5,pad=2)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(.6)
    axes[0].set_ylabel('JS-Walk similarity',labelpad=3)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.5,0))
    return fig,axes

assert __debug__
plt.rcParams.update(st.typography())
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False})
out=Path('GTNfig');out.mkdir(exist_ok=True)
rows=[]
years=np.arange(1995,2025)
def bounds(y,lim):
    y=np.asarray(y,float)
    assert np.isfinite(y).all() and min(lim)<=y.min()<=y.max()<=max(lim),(lim,y.min(),y.max())
def save(key,fig,axes):
    st.check_type(fig)
    from matplotlib.text import Text
    words=' '.join(t.get_text() for t in fig.findobj(Text) if t.get_visible())
    if key in ['M04','M05','S05','S06']:
        assert words.count(r'\overline{P}')==1 and 'pooled-flow' not in words
    if key=='S04':assert 'vs 2024' in words and 'overline' not in words
    for i,a in enumerate(np.ravel(axes)):
        x=a.get_xlim();y=a.get_ylim()
        for line in a.lines:
            if line.get_transform()!=a.transData:continue
            for arr,lim in [(line.get_xdata(),x),(line.get_ydata(),y)]:
                u=np.asarray(arr,float);bounds(u[np.isfinite(u)],lim)
        rows.append([key,i+1,*x,*y,a.get_position().width,a.get_position().height])
    fig.savefig(key+'.png',dpi=220)
    fig.savefig(out/(key+'.pdf'));plt.close(fig);print(key,'OK')
def temporal(ax,lev,code,side,ref):
    sub=df[(df.level==lev)&(df.code==code)&(df.side==side)].sort_values('year')
    assert np.array_equal(sub.year,years)
    y=sub[ref].to_numpy()
    assert np.array_equal(np.isfinite(y),{'initial':years>1995,'yoy':years>1995,'final':years<2024,'pooled':years>0}[ref])
    ax.plot(years,y,lw=1,color=colors[side],label=side.title())
def style(ax,lim):
    ax.set_xticks([1995,2010,2024]);ax.set_xlim(1994,2025)
    ax.set_yticks(np.arange(round(lim[0]*10+0.499),int(lim[1]*10)+1)*.1)
    ax.set_ylim(*lim);ax.grid(alpha=.2,lw=.5);ax.tick_params(length=2,pad=2)
colors={'export':st.EXPORT,'import':st.IMPORT}
titles={'yoy':r'$t$ vs $t-1$','initial':r'$t$ vs 1995','final':r'$t$ vs 2024','pooled':r'$t$ vs $\overline{P}$'}

fig,axes=draw_m04(df)
save('M04',fig,axes)
for key,lev,codes,names in [('M05','product',['293379','190219'],['Lactams','Pasta']),('S05','chapter',['all','29','19'],['All products','Organic chemicals','Cereals']),('S06','section',['all','VI','IV'],['All products','Chemicals','Food, drink & tobacco'])]:
    main=key=='M05';nr=2 if main else 3
    fig,axes=plt.subplots(nr,3,sharex=True,sharey='row',figsize=(st.WIDTH,nr*1.65))
    fig.subplots_adjust(left=.133,right=.973,top=.83 if main else .89,bottom=.14 if main else .1,wspace=.15,hspace=.17)
    for r in range(nr):
        lim=[(.35,.90),(.30,.85)][r] if main else [(.20,.82),(.40,.90),(.25,.80)][r]
        for c in range(3):
            ax=axes[r,c];i=r if main else c
            ref=['yoy','initial','pooled'][c] if main else ['initial','yoy','pooled'][r]
            for side in colors:temporal(ax,'aggregate' if codes[i]=='all' else lev,codes[i],side,ref)
            style(ax,lim)
            if r==0:ax.set_title(titles[ref] if main else names[c])
            if c==0:ax.set_ylabel((names[r] if main else titles[ref])+'\nSimilarity')
            if r==nr-1:ax.set_xlabel('Year')
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',ncol=2,frameon=False)
    if key=='S05':
        assert codes==['all','29','19']
        for ax,ref in zip(axes[:,2],['initial','yoy','pooled']):
            for line,side in zip(ax.lines,colors):
                refdata=df[(df.level=='chapter')&(df.code=='19')&(df.side==side)].sort_values('year')
                np.testing.assert_equal(line.get_ydata(),refdata[ref].to_numpy())
        df[(df.level=='chapter')&df.code.isin(['19','29'])].to_csv('S05_source.csv',index=False)
    save(key,fig,axes)
for key,n in [('S03',2),('S04',3)]:
    fig,axes=plt.subplots(2,n,figsize=(st.WIDTH,4.1),sharex=True,sharey=True)
    fig.subplots_adjust(left=.102,right=.973,top=(.84 if n==2 else .91),bottom=.115,wspace=.13,hspace=.13)
    lim=(.35,.86) if n==2 else (.20,.90)
    for r,side in enumerate(colors):
        if n==2:
            env=pd.read_csv(f.parent/('null_'+side+'.csv'))
            assert len(env)==58 and env['mean'].nunique()>1 and (env.lower<=env.upper).all()
            assert np.isfinite(env[['mean','lower','upper']].values).all()
        for c,ref in enumerate(['yoy','initial','final'][:n]):
            ax=axes[r,c]
            if n==2:
                u=env[env.reference==ref].sort_values('year')
                assert np.array_equal(u.year,years[1:])
                low,high=u.lower.to_numpy(),u.upper.to_numpy()
                ax.fill_between(years[1:],low,high,color='grey',alpha=.22,label='95% pointwise null envelope')
                ax.plot(years[1:],u['mean'],ls='--',lw=.8,color='grey',label='Null mean')
            else:
                a=df[(df.level=='section')&(df.side==side)].pivot(index='year',columns='code',values=ref)
                assert a.shape==(30,21)
                a=a.dropna(how='all');assert len(a)==29 and not a.isna().any().any()
                low,high=a.min(axis=1).to_numpy(),a.max(axis=1).to_numpy()
                ax.fill_between(a.index.to_numpy(),low,high,color=colors[side],alpha=.18)
            bounds(low,lim);bounds(high,lim)
            temporal(ax,'aggregate','all',side,ref);style(ax,lim)
            if r==0:ax.set_title(titles[ref])
            else:ax.set_xlabel('Year')
            if c==0:ax.set_ylabel(side.title()+' similarity')
    if n==2:fig.legend(frameon=False,ncol=2,loc='upper center',handles=axes[0,0].get_legend_handles_labels()[0][:2])
    save(key,fig,axes)
def read(name,**kw):
    return pd.read_csv(src/'outputs/V202601'/(name+'.csv') if '/' in name else Path('B')/(name+'.csv'),**kw)
fitness=read('fitness/fitness_rank_by_baci',index_col=0)
for idx,side in enumerate(colors):
    a=read('communities/chapter_fragmentation_'+side,dtype={'hs_chapter':str})
    assert len(a)==96
    fig,ax=plt.subplots(figsize=(st.WIDTH,3.2))
    x=a.spans_new_chapters;y=a.dominant_share
    bounds(x,(0,35));bounds(y,(0,1))
    ax.scatter(x,y,s=12+a.n_products.to_numpy()*.25,alpha=.65,c=x,cmap='viridis',vmin=0,vmax=35,edgecolors='grey',linewidth=.4)
    ax.axhline(.5,color='grey',ls='--',lw=.8)
    for _,j in a.nlargest(2,'spans_new_chapters',keep='all').iterrows():
        ax.annotate(j.hs_chapter,(j.spans_new_chapters,j.dominant_share),xytext=(3,-8 if j.hs_chapter=='85' else 4),textcoords='offset points')
    ax.set(xlabel='Number of new chapters spanned',ylabel='Dominant new-chapter share',xlim=(0,37),ylim=(0,1.03))
    ax.set_xticks(range(0,36,5));ax.grid(alpha=.2);fig.tight_layout()
    save('S'+str(14+idx),fig,[ax])
    for num,metric,lim in [(21,'score',(0,.00085)),(24,'rank',(36,0)),(26,'rank',(31,0))]:
        a=read(('chapter' if num==26 else 'product')+'_focus')
        fig,axes=plt.subplots(3,3,figsize=(st.WIDTH,5.6),sharex=True,sharey=True)
        for i,(name,code) in enumerate(st.FOCUS):
            ax=axes.flat[i]
            def series(m):
                q=a[(a.econ_baci==code)&(a.side==side)&(a.metric==m)].sort_values('year')
                assert np.array_equal(q.year,years)
                return q[metric].to_numpy()
            v=series('baseline')
            if num==21:
                ax.plot(years,v,color=st.EXPORT,label='Baseline')
                ax.plot(years,series('shocked'),color=st.SHOCK,ls='--',label='Shock-modulated')
                ax.set_yticks(np.arange(5)*2e-4);ax.ticklabel_format(axis='y',style='sci',scilimits=(0,0))
            else:
                if num==24:
                    ax.plot(years,v,color=st.BASELINE,label='Influence rank')
                    ax.plot(years,fitness.loc[code,years.astype(str)].to_numpy(float),color=st.FITNESS,label='Fitness rank')
                else:ax.plot(years,v,color=colors[side],label=side.title()+' influence')
                ax.set_yticks([1,5,10,15,20,25,30]+([35] if num==24 else []))
            for line in ax.lines:
                line.set_linewidth(1)
                yy=np.asarray(line.get_ydata(),float)
                assert np.array_equal(np.isfinite(yy),years>=(1996 if line.get_label()=='Shock-modulated' else 1995))
                bounds(yy[np.isfinite(yy)],lim if num==21 else (1,lim[0]-1))
            ax.set_xticks([1995,2010,2024]);ax.set_xlim(1994,2025);ax.set_ylim(*lim)
            ax.set_title(name);ax.grid(alpha=.2)
            if i%3==0:ax.set_ylabel('Raw influence score' if num==21 else 'Rank (1 = top)')
            if i>=6:ax.set_xlabel('Year')
        fig.subplots_adjust(left=.11,right=.97,bottom=.09,top=.88,hspace=.36,wspace=.25)
        fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='upper center',ncol=2,frameon=False)
        save('S'+str(num+idx),fig,axes)
report=pd.DataFrame(rows,columns='id panel xmin xmax ymin ymax width height'.split())
report.to_csv('axes.csv',index=False)
for key,a in report.groupby('id'):
    assert a[['xmin','xmax','width','height']].round(8).drop_duplicates().shape[0]==1
    for _,r in a.groupby((a.panel-1)//3 if key in ('M05','S05','S06') else np.zeros(len(a))):
        assert len(r[['ymin','ymax']].drop_duplicates())==1
core='M04 M05 S03 S04 S05 S06'.split()
extra='S14 S15 S21 S22 S24 S25 S26 S27'.split()
assert set(report.id)==set(core+extra)
assert len(report)==93
