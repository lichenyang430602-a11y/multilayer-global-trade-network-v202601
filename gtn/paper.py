import csv, json, os, shutil, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from .util import file_hash

def tabular(path,fmt,rows):
    lines=[r'\begin{tabular}{'+fmt+'}',r'\hline']
    for i,row in enumerate(rows):
        lines.append(' & '.join(str(x).replace('_',r'\_') for x in row)+r' \\')
        if not i: lines.append(r'\hline')
    path.write_text('\n'.join(lines+[r'\hline',r'\end{tabular}','']))

def table_one(t,path):
    rows=[['Side','Level','Spectral','Leiden',"Spectral@Leiden’s $k$",'Random p95']]
    for r in t.itertuples():
        rows.append([r.side.title(),r.level.title(),f'{r.spectral:.3f}',f'{r.leiden:.3f} ($k={r.leiden_k}$)',
                     f'{r.spectral_at_leiden_k:.3f}',f'{r.random_p95:.4f}'])
    tabular(path,'llrrrr',rows)
