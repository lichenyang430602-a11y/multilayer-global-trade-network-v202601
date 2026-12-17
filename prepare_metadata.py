import csv,json
from pathlib import Path
a=json.loads(Path('data/V202601/audit.json').read_text())
e=list(csv.DictReader(open('metadata/input_hashes.csv')))
if len(e)!=30 or [(r['year'],r['rows'],r['sha256']) for r in a['annual']] != [(int(r['year']),int(r['rows']),r['sha256']) for r in e]:
    raise ValueError('Check the annual inputs against metadata/input_hashes.csv. Use unmodified HS92 V202601 files.')
assert len(a['nodes'])==234 and len(a['products'])==5018 and sum(r['diagonal'] for r in a['annual'])==0
for file,key,col in [('economies_observed','nodes','country_code'),('products_observed','products','code')]:
    Path('metadata/'+file+'.csv').write_text(col+'\n'+''.join(str(i)+'\n' for i in a[key]))
