import json,zipfile,shutil,runpy,traceback
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from gtn.data import chapter_tensor,load_year
from gtn.core import row_normalize,pairwise
out=Path('summary')
out.mkdir(exist_ok=True)
b=Path('outputs/V202601')
arch=b/'communities/official_chapters_2010'
zips={}
def collect():
 for name in Path('tasks.txt').read_text().split():
    paths=list(Path('runs').glob('*/'+name+'_results.zip'))
    assert len(paths)==1 and Path(name+'.ok').exists(),name
    with zipfile.ZipFile(paths[0]) as z:
        assert z.namelist() and z.testzip() is None,name
    zips[name]=paths[0]
    f=paths[0].parent/'summary.csv'
    if f.exists(): shutil.copyfile(f,out/(name+'.csv'))
 def src(task,f):return zips[task].parent/f
 shutil.copyfile(src('economy_share_2010','pairs.csv'),out/'pairs.csv')
 cases=runpy.run_path('models.py')['cases']
 p=b/'prepared'
 labels=json.load(open(p/'labels.json'))
 codes=np.array(labels['chapters'])
 w=chapter_tensor(load_year(p,2010),labels).astype(float)
 assert w.shape==(96,234,234) and np.all(w.sum((1,2))>0)
 ref=w.sum(2,keepdims=True)*w.sum(1,keepdims=True)/w.sum((1,2),keepdims=True)
 for axis in (1,2): np.testing.assert_allclose(ref.sum(axis),w.sum(axis),rtol=1e-11,atol=1e-7)
 ix=np.triu_indices(96,1)
 rank=[]
 for g in cases:
    side=g.side.iloc[0]
    s=np.load(arch/f'S_chapter_{side}.npy')
    a=ref if side=='export' else ref.transpose(0,2,1)
    v=pairwise(row_normalize(a),jobs=1)
    g=g.set_index(['chapter_a','chapter_b']).loc[list(zip(codes[ix[0]],codes[ix[1]]))].copy()
    np.testing.assert_allclose(g.js_similarity,s[ix],rtol=0,atol=1e-12)
    g['margin_reference']=v[ix]
    g.to_csv(out/f'margins_{side}.csv')
    rank.append([side,len(g),spearmanr(s[ix],v[ix]).statistic])
    order=np.argsort(-np.where(np.eye(96,dtype=bool),-np.inf,s),axis=1,kind='stable')[:,:5]
    pd.DataFrame(codes[order],index=codes,columns=list('12345')).to_csv(out/f'top5_{side}.csv',index_label='chapter')
 pd.DataFrame(rank,columns=['side','pairs','spearman']).to_csv(out/'margin_rank.csv',index=False)
 print('Margin reference',rank)
 for f in arch.glob('*.csv'):shutil.copy(f,out)
 h=pd.read_csv(src('historical_units','annual_comparison.csv'))
 h=h.pivot(index=['scheme','end'],columns='side',values='similarity')
 assert h.shape==(116,2) and h.notna().all().all()
 h['gap']=h['import']-h['export']
 h['change_vs_frozen']=h.gap-h.loc['frozen'].gap.reindex(h.index.get_level_values('end')).to_numpy()
 h.to_csv(out/'historical_gaps.csv')
 print(h.groupby(level=0).gap.agg(['min','max']))
 y=pd.read_csv(src('yoy_benchmark','comparisons.csv'),dtype={'code':str})
 assert len(y)==3422 and y[['js_gap','tv_gap']].notna().all().all()
 np.testing.assert_allclose(y.query("level=='aggregate'").set_index('year').js_gap.sort_index(),h.loc['frozen'].gap.sort_index(),rtol=0,atol=1e-12)
 sign=lambda x: np.sign(x.where(x.abs()>1e-12,0))
 y[sign(y.js_gap)!=sign(y.tv_gap)].to_csv(out/'different_signs.csv',index=False)
 print((out/'yoy_benchmark.csv').read_text())
ok=False
try:
 collect()
 ok=True
except Exception:
 Path('error.txt').write_text(traceback.format_exc())
 traceback.print_exc()

if not ok:raise RuntimeError('See error.txt')
