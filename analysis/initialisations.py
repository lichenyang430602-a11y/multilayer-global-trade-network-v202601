import json,os,sys,itertools,platform
from pathlib import Path
import numpy as np, pandas as pd, sklearn
from sklearn.cluster import k_means
from sklearn.manifold import spectral_embedding
from sklearn.metrics import adjusted_rand_score as ari
from threadpoolctl import threadpool_limits
root=Path(os.environ['GTN_ROOT'])
sys.path.insert(0,str(root))
from gtn.communities import aggregate_tensor,row_normalize,pairwise
side=sys.argv[1]
out=Path(side); out.mkdir()
base=root/'outputs/V202601'; com=base/'communities'
assert len(json.loads((root/'data/V202601/audit.json').read_text())['annual'])==30
ids=json.loads((base/'prepared/labels.json').read_text())['products']
lab=pd.read_csv(com/f'product_labels_{side}.csv',dtype={'product':str}).set_index('product',verify_integrity=True).loc[ids]
w=np.load(base/'prepared/pooled_W.npy',mmap_mode='r')
assert w.shape==(5018,234,234) and len(lab)==5018
arch=lab.new_chapter.to_numpy()
prev=pd.read_csv(Path(os.environ['PHASE3'])/'mechanism_runs.csv')
prev=prev.query('side==@side and data=="V" and method=="fixed_embedding"').set_index(['level','seed'])
grid=[10,30,50,100,200]; seeds=range(10)
print(platform.node(),sklearn.__version__,side,flush=True)
def embed(s,k):
 return spectral_embedding(s,n_components=k,random_state=0,drop_first=False,eigen_solver='arpack',eigen_tol='auto')
def km(x,k,seed,n):
 _,y,loss=k_means(x,k,random_state=seed,n_init=n)
 assert len(set(y))==k and np.isfinite(loss)
 return y,loss
fits={}; rows=[]; controls=[]
def record(kind,n,i,y,loss):
 level='chapter' if kind=='chapter' else 'section'
 fits[kind,n,i]=y
 hs=ari(lab['hs_'+level],y);ref=ari(lab['new_'+level],y)
 row=dict(test=kind,n_init=n,seed=i,inertia=loss,HS_ARI=hs,archive_ARI=ref)
 if level=='section':
  tab=pd.crosstab(lab.hs_section,y);tx=tab.loc['XI'];largest=tab[tab.sum().idxmax()]
  row.update(textile_destinations=(tx>0).sum(),textile_max_share=tx.max()/tx.sum(),largest_sections=(largest>0).sum(),largest_size=largest.sum())
 if kind!='propagated' and n==10:
  r=prev.loc[level,i]
  controls.append(dict(level=level,seed=i,delta_loss=loss-r.inertia,delta_HS=hs-r.vs_HS,delta_archive=ref-r.vs_archive))
 rows.append(row)
with threadpool_limits(limits=8):
 X=embed(np.load(com/f'S_product_{side}.npy'),96)
 H=embed(np.load(com/f'S_new_chapter_{side}.npy'),21)
 for i in seeds:
  for n in grid:
   print('seed',i,'n_init',n,flush=True)
   a,loss=km(X,96,i,n);record('chapter',n,i,a,loss)
   b,loss=km(H,21,i,n);record('section_fixed_chapters',n,i,b[arch],loss)
   ac=aggregate_tensor(w,a,96)
   pc=row_normalize(ac if side=='export' else ac.transpose(0,2,1))
   with threadpool_limits(limits=1): sc=pairwise(pc,jobs=8)
   c,loss=km(embed(sc,21),21,i,n);record('propagated',n,i,c[a],loss)
  pd.DataFrame(rows).to_csv(out/'runs.csv',index=False)
pd.DataFrame(controls).to_csv(out/'baseline_deltas.csv',index=False)
print('phase3 max absolute differences',pd.DataFrame(controls).filter(like='delta').abs().max())
np.savez_compressed(out/'labels.npz',product=np.array(ids,dtype=str),**{'%s_%s_%s'%k:y for k,y in fits.items()})
pairs=[];summary=[]
for (kind,n),df in pd.DataFrame(rows).groupby(['test','n_init']):
 vals=[]
 for i,j in itertools.combinations(seeds,2):
  v=ari(fits[kind,n,i],fits[kind,n,j]);vals.append(v);pairs.append([kind,n,i,j,v])
 r=dict(side=side,test=kind,n_init=n,median_ARI=np.median(vals),min_ARI=min(vals),max_ARI=max(vals),median_HS=df.HS_ARI.median())
 if kind!='propagated':
  final=pd.DataFrame(rows).query('test==@kind and n_init==200').sort_values('seed').inertia.to_numpy()
  loss=df.sort_values('seed').inertia.to_numpy()
  assert np.all(loss>=final-1e-10)
  r.update(median_excess_pct=100*np.median(loss/final-1),max_excess_pct=100*np.max(loss/final-1))
 summary.append(r)
pd.DataFrame(pairs,columns=['test','n_init','i','j','ARI']).to_csv(out/'pairs.csv',index=False)
pd.DataFrame(summary).to_csv(out/'summary.csv',index=False)
print(pd.DataFrame(summary).round(5).to_string(index=False))
print('NINIT COMPLETE',side)
