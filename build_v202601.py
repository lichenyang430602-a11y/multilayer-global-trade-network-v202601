"""Build the separate HS92 V202601 analysis input from ZIPs or annual CSVs."""
import argparse, hashlib, json, re, zipfile
from pathlib import Path
from contextlib import ExitStack
import numpy as np
import pyarrow as pa
import pyarrow.csv as ac
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent
YEARS = range(1995, 2025)
BASE = ROOT / 'data' / 'V202601'
PANEL = BASE / 'baci_1995_2024.parquet'

def discover(folder):
    items = {}
    for path in sorted(folder.iterdir()):
        if path.suffix.lower()=='.zip':
            with zipfile.ZipFile(path) as z:
                names=z.namelist()
        else:
            names=[path.name]
        for name in names:
            if '__MACOSX' in Path(name).parts:
                continue
            match=re.fullmatch(r'BACI_HS92_Y(\d{4})_V202601.csv', Path(name).name)
            if not match:
                continue
            y=int(match[1])
            if y in items or y not in YEARS:
                raise ValueError(f'Duplicate or unexpected year {y}')
            items[y]=(path,name)
    if set(items)!=set(YEARS):
        raise ValueError(f'Missing years {sorted(set(YEARS)-items.keys())}')
    return items

class Reader:
    def __init__(self, src):
        self.src=src
        self.digest=hashlib.sha256()
        self.closed=False
    def read(self,n=-1):
        b=self.src.read(n)
        self.digest.update(b)
        return b
    def close(self):
        self.closed=True
    def readable(self):
        return True

def build(folder):
    items=discover(folder)
    BASE.mkdir(parents=True,exist_ok=True)
    tmp=PANEL.with_suffix('.partial')
    if PANEL.exists() or tmp.exists():
        raise FileExistsError('Use a fresh directory. Existing panel or partial build found.')
    report=[]
    nodes=set()
    products=set()
    schema=pa.schema([(k,pa.int32()) for k in 'tijk']+[('v',pa.float64())])
    with pq.ParquetWriter(tmp,schema,compression='zstd',use_dictionary=['t','i','j','k']) as writer:
        for y,(path,name) in sorted(items.items()):
            rows=loops=zeros=0
            with ExitStack() as stack:
                src=stack.enter_context(stack.enter_context(zipfile.ZipFile(path)).open(name) if path.suffix.lower()=='.zip' else path.open('rb'))
                stream=Reader(src)
                batches=ac.open_csv(stream,read_options=ac.ReadOptions(block_size=8388608,use_threads=False),
                    convert_options=ac.ConvertOptions(column_types=dict(zip(schema.names,schema.types)),include_columns=schema.names))
                for batch in batches:
                    if any(col.null_count for col in batch.columns):
                        raise ValueError(f'Null field in {y}')
                    t,i,j,k,v=[col.to_numpy() for col in batch.columns]
                    if not (np.all(t==y) and np.isfinite(v).all() and np.all(v>=0)):
                        raise ValueError(f'Invalid year or value in {y}')
                    keep=v>0
                    nodes.update(np.unique(i[keep]).tolist())
                    nodes.update(np.unique(j[keep]).tolist())
                    products.update(np.unique(k[keep]).tolist())
                    rows+=len(v)
                    loops+=int((i==j).sum())
                    zeros+=int((~keep).sum())
                    writer.write_batch(batch)
                if not rows or stream.read(1):
                    raise ValueError(f'Incomplete read for {y}')
                report.append(dict(year=y,rows=rows,diagonal=loops,zero=zeros,sha256=stream.digest.hexdigest()))
                print(y,rows,loops,zeros,len(nodes),len(products),flush=True)
    from gtn.util import file_hash
    (BASE/'audit.json').write_text(json.dumps(dict(panel_sha256=file_hash(tmp),annual=report,nodes=sorted(nodes),products=sorted(products)),indent=2))
    tmp.rename(PANEL)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    build(p.parse_args().folder)
