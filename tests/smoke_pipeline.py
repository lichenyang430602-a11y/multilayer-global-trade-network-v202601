"""End-to-end synthetic fixture. Never writes into the real output directory.

Default requires real Leiden. --mock-leiden is for restricted test environments
ONLY: its synthetic partition tests file interfaces, not the Leiden algorithm.
"""
from pathlib import Path
import argparse
import json
import os
import sys
import shutil
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from gtn.util import load_config
from gtn.taxonomy import CHAPTER_TO_SECTION
from gtn import data,temporal,communities,influence,fitness,plots


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--work',type=Path,required=True)
    parser.add_argument('--mock-leiden',action='store_true')
    parser.add_argument('--no-figures',action='store_true')
    args=parser.parse_args(); b=args.work.resolve();b.mkdir(parents=True,exist_ok=True)
    years=list(range(1995,1999));nodes=[156,251,276,380,392,528,724,826,842,4,8,12];nodes=sorted(nodes)
    chapters=['01','10','19','29','39','72','84','97']
    products=[f'{ch}{z:04d}' for ch in chapters for z in [1,2,3]]+['293379','190219'];products=sorted(products)
    pd.DataFrame({'country_code':nodes}).to_csv(b/'economies.csv',index=False)
    pd.DataFrame({'code':products}).to_csv(b/'products.csv',index=False)
    original=pd.read_csv(ROOT/'metadata'/'display.csv')
    original[original.country_code.isin(nodes)].to_csv(b/'country_metadata.csv',index=False)
    rng=np.random.default_rng(34);rows=[]
    for y in years:
        for pi,p in enumerate(products):
            w=rng.lognormal(size=(len(nodes),len(nodes)))*(rng.random((len(nodes),len(nodes)))<.28)
            if pi%5==0 and y==1995: w[0,:]=0; w[:,0]=0
            if pi==3 and y==1996: w[:]=0  # entire layer temporarily inactive
            ii,jj=np.nonzero(w)
            for i,j in zip(ii,jj):rows.append([y,nodes[i],nodes[j],p,float(w[i,j])])
    rows.append(rows[0].copy())  # exact duplicate must be summed, not overwritten
    pd.DataFrame(rows,columns=['t','i','j','k','v']).to_csv(b/'raw.csv',index=False)
    cfg=json.loads((ROOT/'config.json').read_text())
    cfg.update(data_path=str(b/'raw.csv'),out_dir=str(b/'output'),economy_codes=str(b/'economies.csv'),
               product_codes=str(b/'products.csv'),country_metadata=str(b/'country_metadata.csv'),
               start_year=1995,end_year=1998,snapshot_year=1996,
               expected_counts=[len(nodes),len(products),len(chapters),len({CHAPTER_TO_SECTION[c] for c in chapters})],
               k_chapter=8,k_section=3,leiden_knn=4,n_permutations=20,random_ari_trials=10,
               fitness_iterations=40)
    (b/'config.json').write_text(json.dumps(cfg,indent=2));cfg=load_config(b/'config.json')
    os.environ['GTN_N_JOBS']='2'
    if args.mock_leiden:
        def mock(s,k_nn=30,resolutions=(.5,1),seed=0):
            label=np.arange(len(s))%3
            return label,pd.DataFrame({'resolution':[1.0],'k':[3],
                'selection_modularity':[0.0],'weighted_Q_gamma1':[0.0]})
        communities.leiden_benchmark=mock
        print('TEST ONLY: Leiden mocked; this does NOT validate Leiden numerics.',flush=True)
    data.prepare(cfg); temporal.run(cfg);communities.run(cfg)
    influence.run(cfg,'product');influence.run(cfg,'chapter');fitness.run(cfg)
    if not args.no_figures: plots.run(cfg)
    # Same scientific run with a different worker count must resume unchanged.
    os.environ['GTN_N_JOBS']='1'
    data.prepare(cfg);temporal.run(cfg);communities.run(cfg)
    influence.run(cfg,'product');influence.run(cfg,'chapter');fitness.run(cfg)
    report=json.loads((Path(cfg['out_dir'])/'prepared'/'preparation_report.json').read_text())
    assert sum(report['duplicate_rows_summed_by_year'].values())==1
    if not args.no_figures:
        mainfig=list((Path(cfg['out_dir'])/'figures'/'main').glob('main_*.pdf'))
        sifig=list((Path(cfg['out_dir'])/'figures'/'supplementary').glob('si_*.pdf'))
        assert len(mainfig)==9 and len(sifig)==25,(len(mainfig),len(sifig))
    print('Synthetic preparation, analysis, outputs and resume smoke PASS.',flush=True)

if __name__=='__main__': main()
