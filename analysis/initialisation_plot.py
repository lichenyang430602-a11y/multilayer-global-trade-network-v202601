from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,pandas as pd
import plot_style as st
plt.rcParams.update(st.typography())
root=Path.cwd()
df=pd.read_csv(root/'summary.csv')
fig,axes=plt.subplots(1,3,figsize=(st.WIDTH,62/25.4),sharey=True)
fig.subplots_adjust(left=.095,right=.984,bottom=.222,top=.77,wspace=.09)
for ax,(kind,title) in zip(axes,[('chapter','(a) First stage'),('section_fixed_chapters','(b) Fixed first stage'),('propagated','(c) Both stages refitted')]):
 ax.set_title(title,pad=6)
 ax.set_ylim(0,.85);ax.set_xlim(-.55,4.55)
 ax.set_xticks(np.arange(5),['10','30','50','100','200'])
 ax.set_yticks(np.arange(0,.81,.2))
 ax.grid(axis='y',lw=.45,color='#d6dbe0')
 ax.spines[['top','right']].set_visible(False)
 ax.spines[['left','bottom']].set_linewidth(.55)
 ax.tick_params(length=2,pad=3,width=.55)
 for side,color,m,offset in [('export',st.EXPORT,'o',-.12),('import',st.IMPORT,'s',.12)]:
  g=df[(df.side==side)&(df.test==kind)].sort_values('n_init')
  x=np.arange(5)+offset
  ax.errorbar(x,g.median_ARI,yerr=[g.median_ARI-g.q25,g.q75-g.median_ARI],fmt=m,color=color,ms=3.3,mec=color,mew=.8,mfc='white',elinewidth=.95,capsize=1.9,label=side.title())
axes[0].set_ylabel('Pairwise adjusted Rand index',labelpad=4)
fig.text(.54,.04,'K-means initialisations per fit',ha='center')
fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.54,1.015),frameon=False,ncol=2,columnspacing=2,handlelength=1)
st.check_type(fig)
fig.savefig(root/'GTN_ninit_stability.pdf')
fig.savefig(root/'GTN_ninit_stability.png',dpi=190)
