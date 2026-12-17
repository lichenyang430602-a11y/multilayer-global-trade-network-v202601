from pathlib import Path
import pandas as pd,numpy as np
import hashlib,shutil
src=Path('..')
chapters=[f'{i:02d}' for i in range(1,98) if i!=77]
geodata={}
work=src/'outputs/V202601/communities/official_chapters_2010'
for side,key,count in [('export','M06',69),('import','S10',43)]:
    table=work/'gephi'/('chapter_'+side)
    n=pd.read_csv(str(table)+'_nodes.csv',dtype={'Id':str})
    e=pd.read_csv(str(table)+'_edges.csv',dtype={'Source':str,'Target':str})
    sim=np.load(work/('S_chapter_'+side+'.npy'),allow_pickle=False)
    assert n.Id.tolist()==chapters and len(e)==228 and sim.shape==(96,96)
    i,j=np.triu_indices(96,1)
    order=np.lexsort((j,i,-sim[i,j]))[:228]
    assert e.Source.tolist()==np.asarray(chapters)[i[order]].tolist()
    assert e.Target.tolist()==np.asarray(chapters)[j[order]].tolist()
    assert (e.Type=='Undirected').all()
    np.testing.assert_allclose(e.Weight,sim[i[order],j[order]],atol=1e-12,rtol=0)
    visible=set(e.Source)|set(e.Target)
    assert len(visible)==count
    n=n.rename(columns={'Label':'chapter_name'})
    n['Label']=n.Id
    n=n[n.Id.isin(visible)][['Id','Label','chapter_name','community','trade_volume']].copy()
    for col in ('Id','Label'):n[col]='HS'+n[col]
    for col in ('Source','Target'):e[col]='HS'+e[col]
    for name,frame in [('nodes',n),('edges',e)]:
        geodata[key+'_'+side+'/'+name+'.csv']=frame.to_csv(index=False).encode()
        geodata['audit_only/'+table.name+'_'+name+'.csv']=Path(str(table)+'_'+name+'.csv').read_bytes()
    print(key,side,'Gephi',len(n),len(e))
geodata['README.txt']=('Use separate workspaces for M06 and S10. Import nodes.csv first, then edges.csv as undirected. Use community as categorical colour and trade_volume for size. Weight is JS-Walk similarity. Do not rerun community detection. audit_only contains the full unfiltered node lists and original edge tables.').encode()


for path,raw in geodata.items():
    dest=Path('gephi')/path
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_bytes(raw)
fig=Path('GTNfig')
def one(pattern):
    f,=Path('runs').glob('*/'+pattern)
    return f
for key,name in {'M07':'GTN_Figure7_V202601','M09':'figure9_ranks_7pt','S23':'S23','S30':'GTN_ninit_stability',
                 'S11':'GTN_SI11_V202601','S12':'GTN_SI12_V202601','S13':'GTN_SI13_V202601'}.items():
    shutil.copyfile(name+'.pdf',fig/(key+'.pdf'))
for key,name in [('S08','turnover'),('S09','temporal_block_null'),('S19','influence_benchmark'),('S20','product_weights')]:
    shutil.copyfile(one(name+'.pdf'),fig/(key+'.pdf'))
root=Path('outputs/V202601/figures')
for key,num in [('M01',1),('M02',2),('M03',3),('M06',6),('S01',1),('S02',2),('S10',8),('S16',12),('S17',13),('S18',14),('S28',24),('S29',25)]:
    group,stem=('main','main') if key.startswith('M') else ('supplementary','si')
    path,=(root/group).glob(f'{stem}_{num:02d}_*.pdf')
    shutil.copyfile(path,fig/(key+'.pdf'))
files=sorted(fig.glob('*.pdf'))
assert len(files)==39 and len(list(Path('GTNtables').glob('*.csv')))==9
pd.DataFrame([dict(figure=x.stem,sha256=hashlib.sha256(x.read_bytes()).hexdigest(),
        rendering='preview: see gephi/' if x.stem in ('M06','S10') else 'automatic') for x in files]).to_csv('manifest.csv',index=False)
print('39 figure slots, including two network previews. Gephi inputs in gephi/. Nine tables in GTNtables/.')
