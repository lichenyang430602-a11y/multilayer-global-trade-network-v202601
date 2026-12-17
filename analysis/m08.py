import csv, hashlib, io, math, os, zipfile
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter
from matplotlib.transforms import Bbox
annual=Path('outputs/V202601/influence/product/tables/annual_scores_long.csv').read_bytes()
raw=Path('B/figure8_points.csv').read_bytes()
def load(buf):
    out={}
    for r in csv.DictReader(io.StringIO(buf.decode())):
        if r['year']!='2024' or r['metric']!='baseline' or r['side'] not in ('export','import'): continue
        key=(r['label'],r['side'])
        assert key not in out
        out[key]=(r['econ_baci'], float(r['score']),float(r['rank']))
    return out
data=load(raw); ref=load(annual)
assert len(data)==468 and data.keys()==ref.keys()
for k,(code,value,rank) in data.items():
    assert code==ref[k][0] and rank==ref[k][2] and math.isclose(value,ref[k][1],abs_tol=1e-15,rel_tol=0)
ids=sorted(set(i for i,s in data))
assert len(ids)==234
xy={i:(data[i,'export'][1],data[i,'import'][1]) for i in ids}
assert all(data[i,'export'][0]==data[i,'import'][0] and 0<=x<.00095 and 0<=y<.00060 for i,(x,y) in xy.items())
focus='CHN USA GBR JPN DEU FRA ITA ESP NLD'.split()
tops=[]
for j,side in enumerate(['export','import']):
    top=sorted(ids,key=lambda i:-xy[i][j])[:5]
    assert [data[i,side][2] for i in top]==[1,2,3,4,5]
    print(side,top);tops.append(top)
zoom=[i for i,(x,y) in xy.items() if x<=.00030 and y<=.00025]
assert set(zoom)&set(focus)==set('JPN ESP ITA FRA GBR NLD'.split())
print('Zoom:',len(zoom),'of 234 | focal:',sorted(set(zoom)&set(focus)))
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':7,'axes.linewidth':.65,'pdf.fonttype':42,'axes.axisbelow':True,'text.usetex':False})
fig=plt.figure(figsize=(145/25.4,2.53),dpi=180)
small=fig.add_axes([.092,.18,.253,.455])
ax=fig.add_axes([.455,.18,.515,.715])
orange='#e78a16'; blue='#2476b6'; gold='#efb500'
def points(panel,keys,**kw):
    return panel.scatter(*zip(*(xy[i] for i in keys)),**kw)
for panel,keys,sz in [(small,zoom,14),(ax,ids,23)]:
    panel.grid(color='#dcdcdc',lw=.42,alpha=.79)
    panel.tick_params(length=2.1,width=.55,pad=2,labelsize=6.1 if panel==small else 6.8)
    panel.xaxis.set_major_formatter(FormatStrFormatter('%.4f'))
    panel.yaxis.set_major_formatter(FormatStrFormatter('%.5f' if panel==small else '%.4f'))
    base=points(panel,keys,s=5.5 if panel==small else 6.5,c='#8bc5e4',alpha=.26,edgecolors='none')
    assert len(base.get_offsets())==len(keys)
    points(panel,[i for i in focus if i in keys],s=sz,c=orange,edgecolors='#161616',linewidths=.52,zorder=3)
small.set(xticks=[0,.0001,.0002,.0003],yticks=[i*.00005 for i in range(6)],xlim=(0,.00030),ylim=(0,.00025))
small.set_title('Zoom of dense region',fontsize=7,pad=3)
ax.set(xticks=[i*.0002 for i in range(5)],yticks=[i*.0001 for i in range(6)],xlim=(0,.00095),ylim=(0,.00060))
ax.set_title('Export vs Import influence (2024)',fontsize=7.5,pad=4)
ax.set_xlabel('Export influence',labelpad=3); ax.set_ylabel('Import influence',labelpad=3)
for group,size,col in zip(tops,[70,43],[blue,gold]):
    points(ax,group,s=size,facecolors='none',edgecolors=col,linewidths=1.05,zorder=4)
handles=[Line2D([],[],ls='',marker='o',ms=s,mfc=f,mec=e,mew=w) for s,f,e,w in [(4.7,orange,'black',.5),(7.3,'none',blue,1),(6,'none',gold,1)]]
legend=ax.legend(handles,['Nine focal economies','Top 5 export influence','Top 5 import influence'],loc='upper left',frameon=False,fontsize=6.45,borderaxespad=.25,handletextpad=.28,labelspacing=.20)
# These offsets move the labels only. Keep the baseline scores untouched.
offsets={'USA':(-2,-7),'CYM':(-1,-7),'CHE':(-3,-7),'HKG':(-7,4),'MHL':(-7,3),
 'CHN':(-3,-7),'DEU':(3,-7),'JPN':(-2,-6),'ESP':(2,-6),'ITA':(-5,4),'FRA':(4,4),'GBR':(5,-1),'NLD':(3,-5)}
assert set(offsets)==set(focus+tops[0]+tops[1])
labels={}
for i,(dx,dy) in offsets.items():
    labels[i]=ax.annotate(i,xy[i],xytext=(dx,dy),textcoords='offset points',
        ha='right' if dx<0 else 'left',va='bottom' if dy>0 else 'top',fontsize=6.65,
        weight='bold' if i in tops[0]+tops[1] else 'normal',zorder=6)
fig.canvas.draw()
renderer=fig.canvas.get_renderer()
boxes={'legend':legend.get_window_extent(renderer)}
for i,label in labels.items():
    b=label.get_window_extent(renderer)
    for j,b2 in boxes.items():assert not b.overlaps(b2),(i,j)
    assert ax.bbox.contains(*b.min) and ax.bbox.contains(*b.max),i
    for j in labels:
        x,y=ax.transData.transform(xy[j])
        radius=(4.6 if j in tops[0] else 3.6 if j in tops[1] else 2.7)*fig.dpi/72
        assert not b.overlaps(Bbox.from_extents(x-radius,y-radius,x+radius,y+radius)),(i,'marker',j)
    boxes[i]=b
out=Path('GTNfig');out.mkdir(exist_ok=True)
fig.savefig(out/'M08.pdf',metadata={'CreationDate':None})
fig.savefig('M08.png',dpi=300)
Path('figure8_points.csv').write_bytes(raw)
