from pathlib import Path
import pandas as pd,numpy as np,shutil
from gtn.paper import tabular
stage=p6=Path.cwd()
figs=Path('outputs/V202601/figures')
copy=shutil.copyfile
t=stage/'GTNtables';t.mkdir()
copy(figs/'table1_final.tex',t/'main_T1.tex')
copy(figs/'table1_final.csv',t/'main_T1.csv')
def table(n,cols,fmt,rows):
 tabular(t/f'SI_T{n}.tex',fmt,[cols]+rows)
 pd.DataFrame(rows,columns=cols).to_csv(t/f'SI_T{n}.csv',index=False)
cov=pd.read_csv(next(Path('runs').glob('hs6_yoy_*/coverage.csv.gz')),dtype={'hs6':str})
codes={y:set(g.hs6) for y,g in cov[cov.world_value>0].groupby('year')}
assert len(codes)==30 and len(set.union(*codes.values()))==5018
changes=[]
for year in [2002,2007,2012,2017,2022]:
 for end in [year,year+1]:
  x,y=codes[end-1],codes[end]
  changes.append([f'{end-1}--{end}',len(x),len(y),len(y-x),len(x-y)])
table(1,['Years','Start','End','Entries','Exits'],'lrrrr',changes)
for i in range(2,8):
 content=(p6/f'si_table{i}.tex').read_text().splitlines()
 rows=[line.rstrip(' \\').split(' & ') for line in content]
 if i in (3,5):
  assert len(rows)==21 and sum(sum(map(int,r[1:])) for r in rows)==5018
  table(i,['HS',*range(1,22)],'l'+'r'*21,rows)
  file=t/f'SI_T{i}.tex'
  file.write_text(r'\begingroup\scriptsize\setlength{\tabcolsep}{1.3pt}'+'\n'+file.read_text()+'\\endgroup\n')
 elif i in (4,6):table(i,['','HC','HS','SC','SS','L','D'],'lrrrrrr',rows)
 elif i==2:table(i,['Side','Observed ARI','Product shuffle p95','Random merge p95','Merge p'],'lrrrr',rows)
 else:table(i,['Side','Window','Textile groups','Largest textile share','Sections'],'llrrr',rows)
top=[]
for side,num in [('export',20),('import',21)]:
 d=pd.read_csv(p6/f'B/top30_{side}.csv')
 x=pd.read_csv(figs/f'supplementary/si_{num}_cumulative_top30.csv')
 assert len(d)==30 and list(d.econ_baci)==list(x.econ_baci) and x.n_years.eq(30).all()
 np.testing.assert_allclose(d.cumulative_score,x.cumulative_score,rtol=0,atol=1e-14)
 top.append([['{} ({})'.format('BEL' if r.label=='BEL_56' else r.label,r.econ_baci),f'{r.cumulative_score:.6f}'] for r in d.itertuples()])
table(8,['Rank','Export (code)','Score','Import (code)','Score'],'rlrlr',[[j+1]+top[0][j]+top[1][j] for j in range(30)])
