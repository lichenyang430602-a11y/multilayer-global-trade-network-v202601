from pathlib import Path
import numpy as np,pandas as pd,os,itertools
from sklearn.cluster import k_means
from sklearn.manifold import spectral_embedding
from sklearn.metrics import adjusted_rand_score as ari
from threadpoolctl import threadpool_limits
from gtn.communities import spectral
def embed(s,k,rng):
 return spectral_embedding(s,n_components=k,random_state=rng,drop_first=False,eigen_solver='arpack',eigen_tol='auto')
def km(x,k,rng):
 _,y,inertia=k_means(x,k,n_init=10,random_state=rng)
 return y,inertia
rows=[];details=[]
for side in ('export','import'):
 for t,base in [('V',Path('outputs/V202601'))]:
  com=base/'communities'
  d=pd.read_csv(com/f'product_labels_{side}.csv',dtype={'product':str}).set_index('product').loc[__import__('json').loads((base/'prepared/labels.json').read_text())['products']]
  for level,k,stem,hs in [('chapter',96,'product',d.hs_chapter),('section',21,'new_chapter',d.hs_section)]:
   print(side,t,level,flush=True)
   s=np.load(com/f'S_{stem}_{side}.npy')
   def lift(y):return y if k==96 else y[d.new_chapter.to_numpy()]
   with threadpool_limits(limits=8):
    rng=np.random.RandomState(0);x=embed(s,k,rng);y0,_=km(x,k,rng)
    target=d['new_'+level]
    print('replay ARI',ari(target,lift(y0)))
    assert ari(y0,spectral(s,k,0,10))>1-1e-12
    groups={'fixed_embedding':[],'fixed_kmeans_rng':[]}
    for i in range(10):
     for method in groups:
      a=x if method=='fixed_embedding' else embed(s,k,i)
      y,loss=km(a,k,i if method=='fixed_embedding' else 0)
      b=lift(y);groups[method].append(b)
      details.append([side,t,level,method,i,loss,ari(b,target),ari(b,hs)])
    for method,g in groups.items():
     for i,j in itertools.combinations(range(10),2):
      rows.append([side,t,level,method,i,j,ari(g[i],g[j])])
   pd.DataFrame(rows,columns='side data level method i j ARI'.split()).to_csv('mechanism.csv',index=False)
   pd.DataFrame(details,columns='side data level method seed inertia vs_archive vs_HS'.split()).to_csv('mechanism_runs.csv',index=False)
