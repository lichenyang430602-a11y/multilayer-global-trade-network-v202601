import os,shutil
from pathlib import Path
import pandas as pd,numpy as np
from gtn import plots
new=Path(os.environ['NEW'])
out=Path('B')
def read(p):return pd.read_csv(p,float_precision='round_trip')
def eq(a,b):np.testing.assert_allclose(a,b,rtol=1e-11,atol=1e-14,equal_nan=True)
def verify(layer):
 t=new/'influence'/layer/'tables'
 d=read(t/'annual_scores_long.csv')
 keys=['side','metric','econ_baci']
 assert len(d)==234*30*8 and not d.duplicated(keys+['year']).any()
 assert set(d.year)==set(range(1995,2025)) and d.econ_baci.nunique()==234
 absent=d.metric.eq('shocked') & d.year.eq(1995)
 assert d.score.isna().equals(absent) and d['rank'].isna().equals(absent)
 assert np.isfinite(d.loc[~absent,'score']).all()
 expected=d.groupby(['side','metric','year']).score.rank(method='min',ascending=False)
 np.testing.assert_equal(expected.to_numpy(),d['rank'].to_numpy())
 cs=d.groupby(keys).score.agg(['sum','count'])
 saved=read(t/'cumulative_scores.csv').set_index(keys).loc[cs.index]
 eq(cs['sum'],saved.cumulative_score)
 np.testing.assert_equal(cs['count'].values,saved.n_years.values)
 for (side,metric),g in d.groupby(['side','metric']):
  for name in ('rank','score'):
   f=f'{name}_{side}_{metric}_by_baci'
   wide=read(t/(f+'.csv')).set_index('econ_baci')
   wide.columns=wide.columns.astype(int)
   assert wide.shape==(234,30)
   obs=g.pivot(index='econ_baci',columns='year',values=name)
   eq(wide.loc[obs.index,obs.columns].values,obs.values)
 print(layer,'validated ranks',len(d)-absent.sum())
 d.query('year==2024').to_csv(out/f'{layer}_2024.csv',index=False)
 d[d.econ_baci.isin([156,842,826,392,276,251,380,724,528])].to_csv(out/f'{layer}_focus.csv',index=False)
 return d
prod=verify('product')
chapter=verify('chapter')
base=prod[prod.metric.eq('baseline') & prod.side.isin(['export','import'])]
def cumulative(folder):
 c=read(folder/'influence/product/tables/cumulative_scores.csv')
 c=c[c.side.isin(['export','import']) & c.metric.eq('baseline')].sort_values(['side','cumulative_score','econ_baci'],ascending=[True,False,True]).copy()
 c['position']=c.groupby('side').cumcount()+1
 assert len(c)==468 and (c.n_years==30).all()
 return c[['side','econ_baci','label','position','cumulative_score']]
a=cumulative(new)
for side in ['export','import']:
 top=a[(a.side==side)&(a.position<=30)]
 top.to_csv(out/f'top30_{side}.csv',index=False)
base[base.year==2024].to_csv(out/'figure8_points.csv',index=False)
