from pathlib import Path
import pandas as pd
from shutil import copyfile
def one(pattern):
    path,=Path('runs').glob(pattern)
    return path
src=Path('outputs/V202601/communities')
dst=Path('input')
for side in ['export','import']:
    for prefix in ['product_labels_', 'benchmark_labels_']:
        name=prefix+side+'.csv'
        copyfile(src/name,dst/name)
copyfile(src/'table1_recomputed.csv',dst/'table1_final.csv')
copyfile(src/'official_chapters_2010/threshold_sensitivity.csv',dst/'threshold_sensitivity.csv')
for name in ['both_sides_hierarchy','both_sides_contrasts','both_sides_section_examples','export_import_partition_agreement','partition_comparisons','section_structure']:
    copyfile(one('*/'+name+'.csv'),dst/(name+'.csv'))
copyfile(one('windows_*/memberships.csv.gz'),dst/'windows.csv.gz')
stats=[]
for side in ['export','import']:
    a=pd.read_csv(side+'/pairs.csv')
    for (kind,n),g in a.groupby(['test','n_init']):
        assert len(g)==45
        lo,med,hi=g.ARI.quantile([.25,.5,.75])
        stats.append(dict(side=side,test=kind,n_init=n,median_ARI=med,q25=lo,q75=hi))
assert len(stats)==30
pd.DataFrame(stats).to_csv('summary.csv',index=False)
