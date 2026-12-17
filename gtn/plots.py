"""Main figures + all 25 SI figures from saved analysis only.

No raw Parquet, JS-Walk, clustering or PageRank is run here. Network layouts
are presentation; Gephi-ready node/edge CSVs are exported by the analysis.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.collections import LineCollection
from matplotlib.ticker import MaxNLocator
from matplotlib.patches import FancyBboxPatch
import plot_style as st
from .taxonomy import CHAPTER_TO_SECTION, HS_SECTION_LABELS, HS_CHAPTER_LABELS
from .util import atomic_json, file_hash, log


# Fixed manuscript examples, in panel order for Figures 1, 2 and 5.
PRODUCT_CODES = ('293379', '190219')
PRODUCT_NAMES = ('Lactams', 'Pasta')


def save(fig,path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    st.check_type(fig)
    fig.savefig(path.with_suffix('.pdf'))
    fig.savefig(path.with_suffix('.png'),dpi=st.PNG_DPI)
    plt.close(fig); log(f'Figure: {path.name}')


def read_wide(path):
    df=pd.read_csv(path,index_col=0); df.index=df.index.astype(int); df.columns=df.columns.astype(int)
    return df


def setup():
    plt.rcParams.update(st.typography())
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False})


def ref_title(ref,years):
    return {'yoy':r'$t$ vs $t-1$','initial':f'$t$ vs {years[0]}',
            'pooled':r'$t$ vs pooled-flow $\overline{P}$','final':f'$t$ vs {years[-1]}'}[ref]


def temporal_line(ax,df,level,code,ref,side):
    g=df[(df.level==level)&(df.code==str(code))&(df.side==side)].sort_values('year')
    if g.empty: raise ValueError(f'Missing temporal panel {level}/{code}/{side}')
    ax.plot(g.year,g[ref],color=st.EXPORT if side=='export' else st.IMPORT,lw=st.LINEWIDTH,label=side.capitalize())
    ax.grid(alpha=.2)
    if (g.year.min(),g.year.max())==(1995,2024): ax.set_xticks([1995,2010,2024])
    else: ax.xaxis.set_major_locator(MaxNLocator(3,integer=True))


def case_grid(df,panels,out,years,layout='si'):
    refs=['initial','yoy','pooled'] if layout=='si' else ['yoy','initial','pooled']
    nr,nc=(3,len(panels)) if layout=='si' else (len(panels),3)
    fig,axes=plt.subplots(nr,nc,figsize=(st.WIDTH,1.65*nr),squeeze=False)
    for pi,(level,code,title) in enumerate(panels):
        for ri,ref in enumerate(refs):
            r,c=(ri,pi) if layout=='si' else (pi,ri)
            ax=axes[r,c]
            for side in ('export','import'): temporal_line(ax,df,level,code,ref,side)
            if r==0: ax.set_title(title if layout=='si' else ref_title(ref,years))
            if c==0: ax.set_ylabel((ref_title(ref,years) if layout=='si' else title)+'\nSimilarity')
            if r==nr-1: ax.set_xlabel('Year')
    # Shared limits within each manuscript-defined comparison row.
    for r in range(nr):
        limits=[ax.get_ylim() for ax in axes[r]]
        for ax in axes[r]: ax.set_ylim(min(x[0] for x in limits),max(x[1] for x in limits))
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',ncol=2,frameon=False,bbox_to_anchor=(.55,1.0))
    fig.tight_layout(rect=(0,0,1,.95)); save(fig,out)


def temporal_figures(root,main,si,labels):
    out=root/'temporal'; years=labels['years']
    df=pd.read_csv(out/'temporal_series.csv',dtype={'code':str})
    fig,axes=plt.subplots(1,3,figsize=(st.WIDTH,2.4))
    for ax,ref in zip(axes,('yoy','initial','pooled')):
        for side in ('export','import'): temporal_line(ax,df,'aggregate','all',ref,side)
        ax.set_title(ref_title(ref,years)); ax.set_xlabel('Year')
    axes[0].set_ylabel('JS-Walk similarity'); axes[0].legend(frameon=False)
    fig.tight_layout(); save(fig,main/'main_04_temporal')
    case_grid(df,[('product',code,name) for code,name in zip(PRODUCT_CODES,PRODUCT_NAMES)],main/'main_05_products',years,'main')
    case_grid(df,[('aggregate','all','All products'),('chapter','29','Organic chemicals'),('chapter','19','Cereals')],si/'si_05_chapters',years)
    case_grid(df,[('aggregate','all','All products'),('section','VI','Chemicals'),('section','IV','Food, drink & tobacco')],si/'si_06_sections',years)
    fig,axes=plt.subplots(2,2,figsize=(st.WIDTH,4.7),sharex=True)
    for r,side in enumerate(('export','import')):
        null=pd.read_csv(out/f'null_{side}.csv')
        for c,ref in enumerate(('yoy','initial')):
            ax=axes[r,c]; g=null[null.reference==ref]
            ax.fill_between(g.year,g.lower,g.upper,color='grey',alpha=.22,label='95% pointwise null envelope')
            ax.plot(g.year,g['mean'],color='grey',ls='--',lw=.8,label='Null mean')
            temporal_line(ax,df,'aggregate','all',ref,side)
            ax.set_title(ref_title(ref,years)); ax.set_ylabel(f'{side.capitalize()} similarity')
            ax.set_xlabel('Year')
    axes[0,0].legend(frameon=False,fontsize=st.FONT); fig.tight_layout(); save(fig,si/'si_03_null')
    refs=['yoy','initial',st.SI4_REFERENCE]
    fig,axes=plt.subplots(2,3,figsize=(st.WIDTH,4.0),sharex=True)
    for r,side in enumerate(('export','import')):
        sec=df[(df.level=='section')&(df.side==side)]
        for c,ref in enumerate(refs):
            ax=axes[r,c]; env=sec.groupby('year')[ref].agg(['min','max'])
            ax.fill_between(env.index,env['min'],env['max'],alpha=.18,color=st.EXPORT if side=='export' else st.IMPORT)
            temporal_line(ax,df,'aggregate','all',ref,side)
            if r==0: ax.set_title(ref_title(ref,years))
            if c==0: ax.set_ylabel(f'{side.capitalize()} similarity')
            ax.set_xlabel('Year')
    fig.tight_layout(); save(fig,si/'si_04_section_envelopes')
    box=pd.read_csv(out/'chapter_persistence_summary.csv',dtype={'chapter':str})
    split=box.chapter.nunique()==96
    fig,axes=plt.subplots(4 if split else 2,1,figsize=(st.WIDTH,6.5 if split else 4.8),sharey=True)
    for row,side in enumerate(('export','import')):
        frame=box[box.side==side].sort_values('chapter')
        chunks=[frame.iloc[:48],frame.iloc[48:]] if split else [frame]
        for col,g in enumerate(chunks):
            ax=axes[row*len(chunks)+col]
            records=[dict(label=r.chapter,med=r.median,q1=r.q25,q3=r.q75,whislo=r.min,whishi=r.max,mean=r.mean,fliers=[]) for r in g.itertuples()]
            ax.bxp(records,showmeans=True,meanline=True,showfliers=False,widths=.66,patch_artist=True,
                   medianprops={'color':st.IMPORT,'lw':1.05},meanprops={'color':'#bf3026','ls':'-','lw':.9},
                   boxprops={'facecolor':'#dedede','edgecolor':'#777777','lw':.65})
            ax.set_ylabel(side.capitalize()+'\nSimilarity')
            ax.tick_params(axis='x',labelsize=st.FONT,rotation=90,pad=1.5)
            ax.grid(axis='y',alpha=.2)
    axes[-1].set_xlabel('Official HS chapter')
    fig.tight_layout(h_pad=.7)
    save(fig,si/'si_07_persistence')


def contingency_plot(path,out):
    table=pd.read_csv(path,index_col=0); m=table.to_numpy()
    fig,ax=plt.subplots(figsize=(st.WIDTH,5.0))
    image=ax.imshow(m,aspect='auto',cmap='Blues',vmin=0)
    ax.set_xticks(range(m.shape[1]),table.columns)
    ax.set_yticks(range(m.shape[0]),[f'{s}  {HS_SECTION_LABELS[s]}' for s in table.index],fontsize=st.FONT)
    ax.set_xlabel('New section (ordered by number of majority-assigned chapters)')
    for (r,c),v in np.ndenumerate(m):
        if v>0: ax.text(c,r,str(int(v)),ha='center',va='center',fontsize=st.FONT,color='white' if v>m.max()*.5 else 'black')
    cb=fig.colorbar(image,ax=ax,shrink=.7,label='Number of HS chapters')
    cb.locator=MaxNLocator(integer=True); cb.update_ticks()
    fig.tight_layout(); save(fig,out)


def divergence_plot(df,out,kind):
    fig,ax=plt.subplots(figsize=(st.WIDTH,2.7))
    if kind=='envelope':
        g=df.groupby('year').divergence.agg(['min','max','mean'])
        ax.fill_between(g.index,g['min'],g['max'],color=st.EXPORT,alpha=.2,label='Min-max across new sections')
        ax.plot(g.index,g['mean'],'--',color=st.EXPORT,label='Mean across new sections')
    else:
        for c,g in df.groupby('new_section'):
            ax.plot(g.year,g.divergence,lw=.85,label=f'C{c}',color=plt.get_cmap('tab20')((int(c)-1)%20) if c!=21 else 'black',ls='-' if c%2 else '--')
    ax.set_xlim(df.year.min(),df.year.max()); ax.set_ylim(0,1); ax.set_xlabel('Year'); ax.set_ylabel('Divergence')
    if df.year.max()==2024: ax.set_xticks([1995,2000,2005,2010,2015,2020,2024])
    ax.grid(alpha=.2); ax.legend(loc='center left',bbox_to_anchor=(1.01,.5),ncol=2 if kind!='envelope' else 1,fontsize=st.FONT)
    fig.tight_layout(); save(fig,out)


def community_figures(root,main,si):
    out=root/'communities'
    contingency_plot(out/'hierarchy_majority_contingency_export.csv',main/'main_07_hierarchy_contingency')
    contingency_plot(out/'hierarchy_majority_contingency_import.csv',si/'si_09_hierarchy_contingency')
    for side,num in [('export',10),('import',11)]:
        f=pd.read_csv(out/f'chapter_fragmentation_{side}.csv',dtype={'hs_chapter':str})
        fig,ax=plt.subplots(figsize=(st.WIDTH,3.2))
        ax.scatter(f.spans_new_chapters,f.dominant_share,s=12+f.n_products.to_numpy()*.25,alpha=.65,
                   c=f.spans_new_chapters,cmap='viridis',edgecolors='grey',linewidth=.4)
        ax.axhline(.5,color='grey',ls='--',lw=.8)
        for _,r in f.nlargest(2,'spans_new_chapters',keep='all').iterrows():
            ax.annotate(r.hs_chapter,(r.spans_new_chapters,r.dominant_share),xytext=(3,-8 if r.hs_chapter=='85' else 4),textcoords='offset points')
        ax.set_xlabel('Number of new chapters spanned'); ax.set_ylabel('Dominant new-chapter share')
        ax.set_ylim(0,1.03); ax.grid(alpha=.2); fig.tight_layout(); save(fig,si/f'si_{num:02d}_fragmentation')
    de=pd.read_csv(out/'yearly_divergence_export.csv')
    def by_size(side):
        frame=pd.read_csv(out/f'product_labels_{side}.csv')
        counts=frame.groupby('new_section').size()
        return {k:i+1 for i,k in enumerate(sorted(counts.index,key=lambda k:(-counts[k],k)))}

    de['new_section']=de.new_section.map(by_size('export'))
    divergence_plot(de,si/'si_12_divergence_envelope','envelope')
    divergence_plot(de,si/'si_13_divergence_curves','curves')
    di=pd.read_csv(out/'yearly_divergence_import.csv')

    di['new_section']=di.new_section.map(by_size('import'))
    fig,axes=plt.subplots(2,1,figsize=(st.WIDTH,5.3),sharex=True)
    g=di.groupby('year').divergence.agg(['min','max','mean'])
    axes[0].fill_between(g.index,g['min'],g['max'],color=st.IMPORT,alpha=.2)
    axes[0].plot(g.index,g['mean'],color=st.IMPORT,ls='--',label='Mean across new sections')
    for c,g in di.groupby('new_section'): axes[1].plot(g.year,g.divergence,lw=.85,label=f'C{c}',color=plt.get_cmap('tab20')((int(c)-1)%20) if c!=21 else 'black',ls='-' if c%2 else '--')
    for ax in axes: ax.set_ylim(0,1); ax.set_ylabel('Divergence'); ax.grid(alpha=.2)
    axes[0].legend(frameon=False); axes[1].legend(loc='center left',bbox_to_anchor=(1.01,.5),ncol=2,fontsize=st.FONT)
    if di.year.max()==2024: axes[1].set_xticks([1995,2000,2005,2010,2015,2020,2024])
    axes[1].set_xlim(di.year.min(),di.year.max()); axes[1].set_xlabel('Year'); fig.tight_layout(); save(fig,si/'si_14_import_divergence')
    for side in ('export','import'):
        ari=pd.read_csv(out/f'ari_matrix_{side}.csv',index_col=0)
        fig,ax=plt.subplots(figsize=(st.WIDTH,4.0)); image=ax.imshow(ari,cmap='viridis',vmin=-.1,vmax=1)
        ax.set_xticks(range(len(ari)),ari.columns,rotation=30,ha='right',fontsize=st.FONT)
        ax.set_yticks(range(len(ari)),ari.index,fontsize=st.FONT)
        for (r,c),v in np.ndenumerate(ari.to_numpy()): ax.text(c,r,f'{v:.3f}',ha='center',va='center',fontsize=st.FONT,color='white' if v<.4 else 'black')
        fig.colorbar(image,ax=ax,label='ARI'); fig.tight_layout(); save(fig,si/f'additional_ARI_{side}')
    t=pd.read_csv(out/'official_chapters_2010'/'threshold_sensitivity.csv')
    fig,ax=plt.subplots(figsize=(st.WIDTH,2.7))
    for side,g in t.groupby('side'): ax.plot(100*g.kept_fraction,g.ari_sparse_vs_full,'o-' if side=='export' else 's-',color=st.EXPORT if side=='export' else st.IMPORT,label=side.capitalize())
    ax.set_xticks(sorted(100*t.kept_fraction.unique())); ax.set_xlabel('Similarity edges retained (%)'); ax.set_ylabel('ARI: sparse vs full-affinity clustering')
    ax.legend(); ax.grid(alpha=.2); fig.tight_layout(); save(fig,si/'additional_threshold_sensitivity')


def focus_grid(tables,specs,out,kind='rank',insets=False,fitness=None):
    """specs: (side, metric, label, color, linestyle). No plotting-side ranking."""
    frames=[]
    for side,metric,label,color,ls in specs:
        path=fitness if side=='fitness' else tables/f'{kind}_{side}_{metric}_by_baci.csv'
        frames.append((read_wide(path),label,color,ls))
    focus=[(name,code) for name,code in st.FOCUS if code in frames[0][0].index]
    if not focus: focus=[(str(i),int(i)) for i in frames[0][0].index[:9]]
    years=frames[0][0].columns.to_numpy()
    values=np.concatenate([frame.loc[[code for _,code in focus]].to_numpy(float).ravel() for frame,_,_,_ in frames])
    finite=values[np.isfinite(values)]
    if kind=='rank': top=max(20,float(np.max(finite))); ymax=st.RANK_MAIN_MAX or np.ceil(top/5)*5
    else: ymax=float(np.max(finite))*1.07 if finite.size and finite.max()>0 else 1
    fig,axes=plt.subplots(3,3,figsize=(st.WIDTH,5.6),sharex=True,sharey=True)
    for q,(name,code) in enumerate(focus):
        ax=axes.flat[q]
        for frame,label,color,ls in frames: ax.plot(years,frame.loc[code].to_numpy(float),color=color,ls=ls,lw=st.LINEWIDTH,label=label)
        ax.set_title(name); ax.grid(alpha=.2)
        ax.set_ylim((ymax,1) if kind=='rank' else (0,ymax))
        if kind=='rank':
            step=max(5,5*int(np.ceil(ymax/25)))
            ticks=np.unique(np.r_[1,np.arange(step,ymax+1,step)])
            ax.set_yticks(ticks)
        else: ax.ticklabel_format(axis='y',style='sci',scilimits=(0,0)); ax.yaxis.get_offset_text().set_fontsize(st.FONT)
        if q%3==0: ax.set_ylabel('Rank (1 = top)' if kind=='rank' else 'Raw influence score')
        if q>=6: ax.set_xlabel('Year')
        if insets and name in st.INSET_ECONOMIES:
            ins=ax.inset_axes([.30,.12,.67,.48]); ins.patch.set_alpha(1.0)
            for frame,_,color,ls in frames: ins.plot(years,frame.loc[code].to_numpy(float),color=color,ls=ls,lw=.65)
            ins.set_ylim(st.RANK_INSET_MAX,1); ins.set_yticks([1,5,10,15,20]); ins.tick_params(labelsize=st.FONT,pad=1)
            ins.set_xticks([years[0],years[len(years)//2],years[-1]]); ins.grid(alpha=.12)
    for q in range(len(focus),9): axes.flat[q].set_visible(False)
    handles,names=axes.flat[0].get_legend_handles_labels()
    fig.legend(handles,names,loc='upper center',ncol=2,frameon=False,bbox_to_anchor=(.53,1.0))
    fig.subplots_adjust(left=.11,right=.98,bottom=.09,top=.88,hspace=.36,wspace=.25)
    save(fig,out)


def scatter(tables,out,year,metric='baseline',sides=('export','import'),top5=False):
    x=read_wide(tables/f'score_{sides[0]}_{metric}_by_baci.csv')[year]
    y=read_wide(tables/f'score_{sides[1]}_{metric}_by_baci.csv')[year]
    if not x.index.equals(y.index): raise ValueError('Unaligned scatter universes.')
    labels=pd.read_csv(tables/'economy_labels.csv').set_index('econ_baci').label.to_dict()
    focus=[i for _,i in st.FOCUS if i in x.index]
    if top5:
        fig=plt.figure(figsize=(st.WIDTH,4.2)); ax=fig.add_axes([.40,.15,.56,.73]); inset=fig.add_axes([.06,.18,.26,.32])
        axes=[ax,inset]
    else: fig,ax=plt.subplots(figsize=(st.WIDTH,4.0)); axes=[ax]
    for a in axes:
        a.scatter(x,y,s=10,color=st.SCATTER_ALL,alpha=.65,edgecolors='none')
        a.scatter(x.loc[focus],y.loc[focus],s=24,color=st.FOCUS_COLOR,edgecolors='black',linewidths=.45,label='Nine focal economies')
        a.grid(alpha=.18); a.ticklabel_format(axis='both',style='sci',scilimits=(0,0))
    named=set(focus)
    if top5:
        for direction,frame,color in [(sides[0],x,st.TOP_EXPORT),(sides[1],y,st.TOP_IMPORT)]:
            selected=frame.sort_values(ascending=False,kind='mergesort').head(5).index
            named.update(selected)
            ax.scatter(x.loc[selected],y.loc[selected],s=108 if direction==sides[0] else 58,facecolors='none',edgecolors=color,lw=1,label=f'Top 5 {direction}')
        inset.set_xlim(0,max(x.quantile(.85),x.max()*.15)*1.05)
        inset.set_ylim(0,max(y.quantile(.85),y.max()*.15)*1.05)
        inset.tick_params(labelsize=st.FONT); inset.set_title('Dense region',fontsize=st.FONT)
        ax.legend(loc='upper left',bbox_to_anchor=(-.65,.98),fontsize=st.FONT,frameon=False,labelspacing=.85)
    # Deterministic offsets, user-overridable; labels are fitted after draw below.
    texts=[]
    crowded=(metric=='shocked' and len(focus)==9 and len(x)==234 and year==2024)
    if crowded:
        # Keep all economies on the original linear axes. Label the same points in a zoom.
        zoom=ax.inset_axes([.32,.32,.47,.61])
        zoom.scatter(x,y,s=10,color=st.SCATTER_ALL,alpha=.65,edgecolors='none')
        zoom.scatter(x.loc[focus],y.loc[focus],s=20,color=st.FOCUS_COLOR,edgecolors='black',linewidths=.45)
        zoom.set(xlim=(0,1.26*x.loc[focus].max()),ylim=(0,1.20*y.loc[focus].max()))
        zoom.ticklabel_format(axis='both',style='sci',scilimits=(0,0))
        zoom.tick_params(labelsize=st.FONT)
        zoom.grid(alpha=.18)
        for spine in zoom.spines.values(): spine.set_visible(True)
        offsets={'CHN':(-16,6),'DEU':(6,-6),'USA':(4,3),'FRA':(-18,4),'NLD':(6,4),
                 'ITA':(-21,0),'GBR':(5,-8),'ESP':(4,-9),'JPN':(-10,-11)}
        for node in focus:
            zoom.annotate(labels[node],(x[node],y[node]),xytext=offsets[labels[node]],
                          textcoords='offset points',fontsize=st.FONT,
                          arrowprops=dict(arrowstyle='-',lw=.45,color='#647587',shrinkB=2.7))
        ax.add_patch(plt.Rectangle((0,0),zoom.get_xlim()[1],zoom.get_ylim()[1],fill=False,ls='--',lw=.6,color='#657a8b'))
    role=sides==('supplier','demand') and year==2024 and len(focus)==9 and len(x)==234
    close={251,380,392} if role else set()
    if role:
        # These three points almost coincide. All coordinates stay in the main axes.
        zoom=ax.inset_axes([.65,.34,.30,.35])
        zoom.scatter(x,y,s=10,color=st.SCATTER_ALL,alpha=.65,edgecolors='none')
        ids=sorted(close)
        zoom.scatter(x.loc[ids],y.loc[ids],s=20,color=st.FOCUS_COLOR,edgecolors='black',linewidths=.45)
        dx=x.loc[ids].max()-x.loc[ids].min()
        dy=y.loc[ids].max()-y.loc[ids].min()
        zoom.set(xlim=(x.loc[ids].min()-.6*dx,x.loc[ids].max()+.6*dx),
                 ylim=(y.loc[ids].min()-dy,y.loc[ids].max()+dy))
        zoom.ticklabel_format(axis='both',style='sci',scilimits=(0,0))
        zoom.tick_params(labelsize=st.FONT)
        zoom.grid(alpha=.2)
        for spine in zoom.spines.values(): spine.set_visible(True)
        for node in ids:
            zoom.annotate(labels[node],(x[node],y[node]),xytext={251:(-15,5),380:(4,5),392:(4,-6)}[node],
                          textcoords='offset points',fontsize=st.FONT)
        ax.add_patch(plt.Rectangle((zoom.get_xlim()[0],zoom.get_ylim()[0]),np.ptp(zoom.get_xlim()),np.ptp(zoom.get_ylim()),
                                   fill=False,ls='--',lw=.6,color='#657a8b'))
    for q,node in enumerate([] if crowded else sorted(named-close)):
        offsets={}
        if top5:
            offsets={'CHN':(-18,6),'DEU':(5,6),'ITA':(-15,6),'FRA':(4,7),'ESP':(-6,-11),
                     'JPN':(-16,4),'GBR':(5,-5),'USA':(6,1),'CYM':(-15,8)}
        elif sides==('supplier','demand'):
            offsets={'GBR':(-17,3),'ESP':(-15,-6)}
        elif 'chapter' in str(tables):
            offsets={'FRA':(-14,6),'NLD':(4,6),'USA':(-16,4)}
        dx,dy=st.SCATTER_LABEL_OFFSETS.get(str(node),offsets.get(labels.get(node),(4,4)))
        texts.append(ax.annotate(labels.get(node,str(node)),(x[node],y[node]),xytext=(dx,dy),textcoords='offset points',fontsize=st.FONT))
    ax.set_xlim(left=0); ax.set_ylim(bottom=0)
    ax.set_xlabel(f'{sides[0].capitalize()} {metric} influence')
    ax.set_ylabel(f'{sides[1].capitalize()} {metric} influence'); ax.set_title(str(year))
    if not top5: fig.tight_layout()
    # Resolve overlaps in display coordinates only, never alter numeric coordinates.
    fig.canvas.draw(); renderer=fig.canvas.get_renderer(); placed=[]
    for text in texts:
        box=text.get_window_extent(renderer).expanded(1.07,1.12)
        dx,dy=text.get_position()
        for attempt in range(24):
            if not any(box.overlaps(b) for b in placed): break
            text.set_position((dx,dy+5*(attempt+1)))
            box=text.get_window_extent(renderer).expanded(1.07,1.12)
        placed.append(box)
    save(fig,out)


def influence_figures(root,main,si,labels):
    product=root/'influence'/'product'/'tables'; chapter=root/'influence'/'chapter'/'tables'
    year=labels['years'][-1]
    specs=[('export','baseline','Export baseline',st.INFLUENCE_EXPORT,'-'),
           ('export','shocked','Export shock-modulated',st.INFLUENCE_EXPORT,'--'),
           ('import','baseline','Import baseline',st.INFLUENCE_IMPORT,'-'),
           ('import','shocked','Import shock-modulated',st.INFLUENCE_IMPORT,'--')]
    scatter(product,main/'main_08_export_import',year,top5=True)
    focus_grid(product,specs,main/'main_09_influence_ranks',insets=True)
    for side,num in [('export',15),('import',16)]:
        specs=[(side,'baseline','Baseline',st.EXPORT,'-'),(side,'shocked','Shock-modulated',st.SHOCK,'--')]
        focus_grid(product,specs,si/f'si_{num:02d}_raw_scores',kind='score')
    scatter(product,si/'si_17_shocked_scatter',year,metric='shocked')
    for side,num in [('export',18),('import',19)]:
        specs=[(side,'baseline','Influence rank',st.BASELINE,'-'),('fitness','','Fitness rank',st.FITNESS,'-')]
        focus_grid(product,specs,si/f'si_{num:02d}_fitness',fitness=root/'fitness'/'fitness_rank_by_baci.csv')
    cumulative=pd.read_csv(product/'cumulative_scores.csv')
    for side,num in [('export',20),('import',21)]:
        g=cumulative[(cumulative.side==side)&(cumulative.metric=='baseline')]
        g=g.sort_values(['cumulative_score','econ_baci'],ascending=[False,True]).head(30)
        fig,ax=plt.subplots(figsize=(st.WIDTH,5.5))
        ax.barh(np.arange(len(g)),g.cumulative_score,color=st.BASELINE,height=.7)
        ax.set_yticks(range(len(g)),g.label,fontsize=st.FONT); ax.invert_yaxis()
        ax.set_xlabel(f'Cumulative baseline {side} influence, {labels["years"][0]}-{year}')
        ax.grid(axis='x',alpha=.2); fig.tight_layout(); save(fig,si/f'si_{num:02d}_cumulative_top30')
        g.to_csv(si/f'si_{num:02d}_cumulative_top30.csv',index=False)
    for side,num in [('export',22),('import',23)]:
        focus_grid(chapter,[(side,'baseline',side.capitalize()+' influence',st.EXPORT if side=='export' else st.IMPORT,'-')],si/f'si_{num:02d}_chapter_ranks')
    scatter(chapter,si/'si_24_chapter_scatter',year)
    scatter(product,si/'si_25_role_scatter',year,sides=('supplier','demand'))


from .slice_layout import layout as flow_layout

def slice_matrix(root, labels, kind, code, year):
    path=root/'temporal'/'flow_examples'/f'{kind}_{code}_{year}.npy'
    if path.exists():
        return np.load(path,allow_pickle=False)
    # Earlier temporal stages exported HS10 but omitted HS19. Read the
    # prepared year without modifying a linked v5.1 output directory.
    if (kind,code)!=('chapter','19'):
        raise FileNotFoundError(path)
    from .data import load_year,chapter_tensor
    return chapter_tensor(load_year(root/'prepared',year),labels)[labels['chapters'].index('19')]


def paired_flows(arrays, kind, codes, year):
    """Common active economies, then top 15% per layer; omit only joint isolates."""
    active=[(a>0).any(1)|(a>0).any(0) for a in arrays]
    eligible=active[0]&active[1]
    selected=[]; rows=[]
    for a,c in zip(arrays,codes,strict=True):
        i,j=np.nonzero((a>0)&eligible[:,None]&eligible[None,:])
        w=a[i,j]
        if len(w)==0: raise ValueError('Empty restricted network')
        order=pd.Series(w).sort_values(ascending=False).index.to_numpy()
        take=order[:int(np.ceil(.15*len(w)))]
        selected.append((i[take],j[take],w[take]))
        rows.append(dict(level=kind,code=c,year=year,kept_fraction=.15,
                         original_positive=int((a>0).sum()),initial_common=int(eligible.sum()),
                         positive_entries=len(i),selected_edges=len(take)))
    keep=np.unique(np.concatenate([np.union1d(i,j) for i,j,w in selected]))
    pairs=[]
    for (i,j,w),row in zip(selected,rows):
        # Same row-major drawing order as the B_shared diagnostic.
        ix=np.lexsort((j,i))
        i,j,w=i[ix],j[ix],w[ix]
        row.update(common_nodes=len(keep),displayed_edges=len(i),
                   isolated=len(keep)-len(np.union1d(i,j)),self_loops_displayed=int((i==j).sum()))
        pairs.append((np.searchsorted(keep,i),np.searchsorted(keep,j),w))
    return keep,pairs,rows


def flow_pair(root,labels,kind,codes,titles,out,year,names):
    arrays=[slice_matrix(root,labels,kind,c,year) for c in codes]
    common, panels, counters = paired_flows(arrays, kind, codes, year)
    width=72*st.WIDTH
    half=width/4
    tracks=1 if len(common)<=55 else 2 if len(common)<=112 else 3
    height,positions,starts,normals,anchors,angles=flow_layout(len(common),half,tracks)
    panel=2*height+16
    fig=plt.figure(figsize=(st.WIDTH,panel/72))
    axes=[fig.add_axes([i/2,0,.5,2*height/panel]) for i in range(2)]
    records=[]
    for ax,(i,j,weights),title,color,code in zip(axes,panels,titles,st.PRODUCT_COLORS,codes,strict=True):
        take=np.arange(len(weights))
        scaled=(weights-weights.min())/(np.ptp(weights) or 1.) if len(take) else np.array([])
        for k,z in enumerate(take):
            start,end=positions[i[z]],positions[j[z]]
            if i[z]==j[z]:
                # Source data may contain self-trade; do not draw a zero-length edge.
                ax.add_patch(plt.Circle(start-1.5*start/np.linalg.norm(start),1.35,fill=False,color=color,lw=.05+1.95*scaled[k],alpha=.03+.97*scaled[k]))
            else:
                short=np.linalg.norm(start-end)<9
                ax.annotate('',xy=end,xytext=start,arrowprops=dict(arrowstyle='-|>',
                    connectionstyle='arc3,rad=.1',
                    shrinkA=.45 if short else 1.2,shrinkB=.55 if short else 1.2,
                    color=color,lw=.05+1.95*scaled[k],alpha=.03+.97*scaled[k],mutation_scale=3.2))
        for z in range(len(common)):
            xy=positions[z]; node=labels['nodes'][common[z]]
            ax.scatter(*xy,s=5 if kind=="product" else 1.2,linewidths=0,color=color,zorder=3)
            name=names.get(node,str(node))
            if len(name)>3: name=str(node)
            records.append(dict(layer=code,baci=node,label=name,x=xy[0],y=xy[1],
                                incoming=int(np.sum(j==z)),outgoing=int(np.sum(i==z))))
            lead=np.stack([xy,starts[z],anchors[z]-normals[z]*7])
            ax.plot(*lead.T,lw=.32,color=color,alpha=.60,zorder=2)
            # Centre capital letters and digits by their ink height, not by the
            # full line height (which includes unused space below the baseline).
            rad=np.radians(angles[z])
            origin=anchors[z]+.3645*st.FONT*np.array([np.sin(rad),-np.cos(rad)])
            ax.text(*origin,name,fontsize=st.FONT,ha='center',va='baseline',rotation_mode='anchor',
                    family='DejaVu Sans Mono',rotation=angles[z],color='#121c26',zorder=5)
        ax.set_xlim(-half,half); ax.set_ylim(-height,height)
        ax.set_aspect('equal'); ax.axis('off'); ax.set_title(title,pad=3)
    save(fig,out)
    pd.DataFrame(records,columns=['layer','baci','label','x','y','incoming','outgoing']).to_csv(
        Path(out).with_suffix('.nodes.csv'),index=False)
    pd.DataFrame(counters).to_csv(Path(out).with_suffix('.thresholds.csv'),index=False)


def chapter_network(root,side,out):
    """Saved graph + fixed layout seed. Optional Gephi coordinates take precedence.
    Auto layout is a preview, NOT claimed to reproduce an old Gephi screenshot.
    """
    import networkx as nx
    base=root/'communities'/'official_chapters_2010'
    nodes=pd.read_csv(base/'gephi'/f'chapter_{side}_nodes.csv',dtype={'Id':str})
    edges=pd.read_csv(base/'gephi'/f'chapter_{side}_edges.csv',dtype={'Source':str,'Target':str})
    g=nx.Graph()
    for r in nodes.itertuples(): g.add_node(r.Id)
    for r in edges.itertuples(): g.add_edge(r.Source,r.Target,weight=r.Weight)
    visible=[i for i in g if g.degree(i)>0]; g=g.subgraph(visible).copy()
    coordinates=base/'gephi'/f'positions_{side}.csv'
    if coordinates.exists():
        c=pd.read_csv(coordinates,dtype={'Id':str}).set_index('Id')
        if not set(visible).issubset(c.index): raise ValueError(f'Missing Gephi positions: {coordinates}')
        pos={i:c.loc[i,['x','y']].to_numpy(float) for i in visible}; mode='user_Gephi_positions'
    else: pos=nx.spring_layout(g,seed=0,iterations=200,weight='weight'); mode='automatic_spring_preview'
    nodes=nodes.set_index('Id'); volume=nodes.loc[visible,'trade_volume'].to_numpy()
    sizes=25+220*np.sqrt(volume/max(volume.max(),1)) if len(visible) else []
    colors=nodes.loc[visible,'community'].to_numpy()
    fig,ax=plt.subplots(figsize=(st.WIDTH,5.0))
    nx.draw_networkx_edges(g,pos,ax=ax,width=.65,alpha=.35)
    nx.draw_networkx_nodes(g,pos,ax=ax,nodelist=visible,node_size=sizes,node_color=colors,cmap=plt.get_cmap(st.COMMUNITY_CMAP),linewidths=.4,edgecolors='white')
    nx.draw_networkx_labels(g,pos,ax=ax,labels={i:nodes.loc[i,'Label'] for i in visible},font_size=st.FONT)
    ax.axis('off'); fig.tight_layout(); save(fig,out)
    atomic_json(Path(out).with_suffix('.layout.json'),dict(layout=mode,analytical_nodes=len(nodes),visible_nodes=len(visible),edges=g.number_of_edges()))


def hs_hierarchy(main,labels):
    fig=plt.figure(figsize=(st.WIDTH,1.86))
    ax=fig.add_axes([0,0,1,1],xlim=(0,650),ylim=(0,186))
    ax.axis('off')
    centers=(96,325,554)
    for x,title,count in zip(centers,('HS6 product','HS chapter','HS section'),
                              (f"{len(labels['products']):,} observed products",f"{len(labels['chapters'])} active chapters",f"{len(labels['sections'])} sections")):
        ax.text(x,167,title,ha='center',va='center',fontsize=st.FONT,weight='bold',color='#202936')
        ax.text(x,148,count,ha='center',va='center',fontsize=st.FONT,color='#485360')
    for y,color,product,name in zip((101,36),st.PRODUCT_COLORS,PRODUCT_CODES,PRODUCT_NAMES):
        chapter=product[:2]
        section=CHAPTER_TO_SECTION[chapter]
        codes=(product,chapter,section)
        names=(name,{'29':'Organic chemicals','19':'Cereal preparations'}[chapter],HS_SECTION_LABELS[section])
        for i,(x,code,name) in enumerate(zip(centers,codes,names)):
            ax.add_patch(FancyBboxPatch((x-91,y-27),182,54,boxstyle='round,pad=0,rounding_size=5',
                         facecolor=matplotlib.colors.to_rgba(color,.075),edgecolor=color,lw=.85))
            ax.text(x,y+9,code,ha='center',va='center',fontsize=st.FONT,weight='bold',color=color)
            ax.text(x,y-11,name,ha='center',va='center',fontsize=st.FONT,color='#182431')
            if i<2:
                ax.annotate('',xy=(x+134,y),xytext=(x+95,y),
                            arrowprops=dict(arrowstyle='-|>',color=color,lw=1.15,mutation_scale=10))
    save(fig,main/'main_01_hs_hierarchy')


def schematics(main,labels):
    hs_hierarchy(main,labels)
    # Illustrative memberships only. Keep all 15 products throughout.
    original=[list(range(i,i+5)) for i in (1,6,11)]
    groups=[[1,2,5,6,7],[3,4,8,9,13],[10,11,12,14,15]]
    assert sorted(sum(groups,[]))==list(range(1,16))
    fig,ax=plt.subplots(figsize=(st.WIDTH,2.55))
    fig.subplots_adjust(0,0,1,1)
    ax.set(xlim=(0,18),ylim=(0,7)); ax.axis('off')
    ink='#17324b'
    def product(x,y,n):
        color=(st.IMPORT,st.EXPORT,'#49776B')[(n-1)//5]
        ax.add_patch(FancyBboxPatch((x-.43,y-.28),.86,.56,boxstyle='round,pad=0.01,rounding_size=0.17',
                                   facecolor=color,edgecolor='white',lw=.6,zorder=3))
        ax.text(x,y,f'P{n}',size=st.FONT,ha='center',va='center',color='white',zorder=4)
    for x,title in zip([2.1,9,15.9],['Official HS chapters','JS-Walk similarity','New chapters']):
        ax.text(x,6.58,title,ha='center',weight='bold',size=st.FONT,color=ink)
    for x,sets,labels_ in [(2.1,original,['CH 1','CH 2','CH 3']),(15.9,groups,['A','B','C'])]:
        for i,(group,title) in enumerate(zip(sets,labels_)):
            u=x+1.24*(i-1)
            ax.text(u,5.62,title,ha='center',size=st.FONT,color=ink)
            for j,n in enumerate(group): product(u,4.95-.91*j,n)
    for j,(name,group) in enumerate(zip('ABC',groups)):
        y=5.24-1.84*j
        ax.add_patch(FancyBboxPatch((5.45,y-.79),7.1,1.58,boxstyle='round,pad=.02,rounding_size=.45',
                                    fc='#f1f6fa',ec='#cedde7',lw=.5))
        ax.text(5.94,y,name,ha='center',va='center',weight='bold',color=ink)
        pts=[(6.95+1.22*i,y+(.35 if i%2 else -.33)) for i in range(5)]
        for i,jj in [(0,1),(1,2),(2,3),(3,4),(0,2),(1,3),(2,4)]:
            ax.plot(*zip(pts[i],pts[jj]),color='#8ba5b5',lw=.8)
        for (x,v),n in zip(pts,group): product(x,v,n)
    for x in (4.67,13.33):
        ax.annotate('',xy=(x+.65,3.35),xytext=(x-.65,3.35),arrowprops=dict(arrowstyle='->',color=ink))
    ax.text(9,.24,'Illustrative example. Colours indicate the original HS chapters.',ha='center',size=st.FONT,color=ink)
    save(fig,main/'main_03_reconstruction_schematic')


def run(cfg):
    root=Path(cfg['out_dir'])
    required=[root/'prepared'/'COMPLETE',root/'temporal'/'COMPLETE',root/'communities'/'COMPLETE',
              root/'influence'/'product'/'COMPLETE',root/'influence'/'chapter'/'COMPLETE',root/'fitness'/'COMPLETE']
    missing=[str(p) for p in required if not p.exists()]
    if missing: raise FileNotFoundError('Required stages not complete:\n'+'\n'.join(missing))
    labels=json.loads((root/'prepared'/'labels.json').read_text())
    figures=root/'figures'; main=figures/'main'; si=figures/'supplementary'
    main.mkdir(parents=True,exist_ok=True); si.mkdir(parents=True,exist_ok=True); setup()
    from .influence import display_labels
    names=display_labels(cfg,labels['nodes'])
    if (figures/'paper').exists():
        raise FileExistsError('Preserve the existing paper collection by moving figures/paper before rerunning.')
    schematics(main,labels)
    flow_pair(root,labels,'product',PRODUCT_CODES,PRODUCT_NAMES,main/'main_02_trade_flows',cfg['snapshot_year'],names)
    flow_pair(root,labels,'chapter',['29','19'],['Organic Chemicals','Cereals'],si/'si_01_chapter_flows',cfg['snapshot_year'],names)
    flow_pair(root,labels,'section',['VI','IV'],['Chemicals','Food, drink & tobacco'],si/'si_02_section_flows',cfg['snapshot_year'],names)
    temporal_figures(root,main,si,labels); community_figures(root,main,si)
    chapter_network(root,'export',main/'main_06_chapter_network')
    chapter_network(root,'import',si/'si_08_chapter_network')
    influence_figures(root,main,si,labels)
    paper=False
    paths=sorted(str(p.relative_to(root)) for folder in [main,si] for p in folder.glob('*.pdf'))
    for prefix,total,folder in [('main',9,main),('si',25,si)]:
        for num in range(1,total+1):
            if len(list(folder.glob(f'{prefix}_{num:02d}_*.pdf')))!=1:
                raise RuntimeError(f'Missing/ambiguous figure {prefix} {num}. See {folder}')
    atomic_json(figures/'figure_manifest.json',dict(files=paths,si4_reference=st.SI4_REFERENCE,
        main_figure7='HS6 flows by product count' if paper else 'majority assignments',si_figure9='pooled HS6 hierarchy majority assignments',
        scores='raw',full_period='cumulative; zeros retained',rank='read saved rank tables',
        style_sha256=file_hash(Path(st.__file__)),
        note='See layout JSON files. Use paper/ for manuscript numbering.'))
    table=pd.read_csv(root/'communities'/'table1_recomputed.csv')
    table.to_csv(figures/'table1_final.csv',index=False)
    from .paper import table_one
    table_one(table,figures/'table1_final.tex')
    atomic_json(figures/'RESULT_SUMMARY.json',dict(counts=cfg['expected_counts'],years=labels['years'],
        self_trade=cfg['self_trade'],table1=table.to_dict(orient='records'),
        warning='Update numerical statements and captions from these outputs; old SI values are not expected targets.'))
    log('Core figures exported.')
