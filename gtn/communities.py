"""HS6 hierarchy (pooled) and separate official-chapter snapshot (2010)."""
from __future__ import annotations
import json
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
from sklearn.cluster import SpectralClustering
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits
from .core import row_normalize, pairwise
from .data import load_year, chapter_tensor
from .taxonomy import CHAPTER_TO_SECTION, HS_SECTION_LABELS, HS_CHAPTER_LABELS
from .util import (log, atomic_npy, atomic_json, bind_manifest, stage_identity, n_jobs)

def spectral(s,k,seed=0,n_init=10):
    if not 1<=k<=len(s):raise ValueError('Invalid spectral cluster count.')
    if k==1:return np.zeros(len(s),dtype=int)
    if k==len(s):return np.arange(k,dtype=int)
    return SpectralClustering(n_clusters=k,affinity='precomputed',random_state=seed,
                             assign_labels='kmeans',n_init=n_init).fit_predict(s)


def aggregate_tensor(a,labels,k):
    b=np.zeros((k,)+a.shape[1:],dtype=np.float64)
    for i,c in enumerate(labels):b[int(c)]+=a[i]
    return b


def dominant(labels):
    """Most frequent; deterministic smallest-original-ID tie break."""
    counts=Counter(map(int,labels))
    return min(counts,key=lambda c:(-counts[c],c))


def contingency(assignments,k):
    """Input: one row per official chapter, with 'chapter' and 'community'.
    All k columns retained, including communities receiving no majority chapter.
    """
    if assignments.chapter.duplicated().any():raise ValueError('Duplicate chapter assignments.')
    sections=list(HS_SECTION_LABELS)
    m=np.zeros((len(sections),k),dtype=int)
    for r in assignments.itertuples():
        m[sections.index(CHAPTER_TO_SECTION[r.chapter]),int(r.community)]+=1
    counts=m.sum(axis=0)
    order=sorted(range(k),key=lambda c:(-int(counts[c]),c))
    mapping=pd.DataFrame(dict(original_community=order,display_community=range(1,k+1),
                              n_hs_chapters=counts[order]))
    table=pd.DataFrame(m[:,order],index=sections,columns=range(1,k+1))
    table.index.name='hs_section'
    assert table.to_numpy().sum()==len(assignments)
    return table,mapping


def save_gephi(s,ids,labels,volumes,out,prefix,keep_fraction=.05,display_labels=None,node_names=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    iu=np.triu_indices(len(ids),1);weights=s[iu]
    n_keep=max(1,int(np.ceil(len(weights)*keep_fraction))) if len(weights) else 0
    order=np.lexsort((iu[1],iu[0],-weights))[:n_keep]
    nodes=pd.DataFrame(dict(Id=ids,Label=node_names if node_names is not None else [str(x) for x in ids],
                            community=labels if display_labels is None else display_labels,
                            community_original=labels,trade_volume=volumes))
    # All analytical nodes retained; Gephi can hide isolates for display only.
    nodes.to_csv(out/f'{prefix}_nodes.csv',index=False)
    pd.DataFrame(dict(Source=np.asarray(ids)[iu[0][order]],Target=np.asarray(ids)[iu[1][order]],
                      Weight=weights[order],Type='Undirected')).to_csv(out/f'{prefix}_edges.csv',index=False)


def leiden_benchmark(s,k_nn=30,resolutions=(.5,1,1.5,2,3,5,10),seed=0):
    try:
        import igraph as ig
        import leidenalg
    except ImportError as exc:
        raise ImportError('Install python-igraph and leidenalg. '
                          'A run without Leiden cannot reproduce all Table 1 columns.') from exc
    n=len(s);k=min(k_nn,n-1)
    if k<1:raise ValueError('Leiden needs at least two products.')
    sn=s.copy();np.fill_diagonal(sn,-np.inf)
    near=np.argpartition(-sn,k,axis=1)[:,:k]
    edges=sorted({tuple(sorted((i,int(j)))) for i in range(n) for j in near[i] if i!=j})
    g=ig.Graph(n=n,edges=edges,directed=False);g.es['weight']=[float(s[i,j]) for i,j in edges]
    sweep=[];best=None
    for res in resolutions:
        p=leidenalg.find_partition(g,leidenalg.RBConfigurationVertexPartition,
            weights='weight',resolution_parameter=res,seed=seed)
        # Manuscript specifies a WEIGHTED graph. Compare standard weighted Q
        # at gamma=1 across candidate partitions, not gamma-dependent quality.
        # Retain the old script's attribute for auditing; never silently ignore weights.
        legacy_q=float(p.modularity)
        q=float(g.modularity(p.membership,weights='weight',resolution=1))
        row=dict(resolution=res,k=len(p),selection_modularity=q,legacy_attribute_modularity=legacy_q)
        sweep.append(row)
        if best is None or q>best[0]:best=(q,np.asarray(p.membership),res)
    return best[1],pd.DataFrame(sweep)


def random_ari(reference,k,n=100,seed=0):
    rng=np.random.RandomState(seed)
    a=[adjusted_rand_score(reference,rng.randint(0,k,size=len(reference))) for _ in range(n)]
    return float(np.percentile(a,95))



def hierarchy_outputs(labels,new_ch,new_sec,volumes,out,side,k_sections):
    products=labels['products']; chapters=np.asarray([p[:2] for p in products])
    lab=pd.DataFrame(dict(product=products,new_chapter=new_ch,new_section=new_sec,hs_chapter=chapters,
                          hs_section=[CHAPTER_TO_SECTION[c] for c in chapters]))
    lab.to_csv(out/f'product_labels_{side}.csv',index=False)
    assignments=[]; frag=[]
    for ch,g in lab.groupby('hs_chapter',sort=True):
        counts=g.new_chapter.value_counts()
        frag.append(dict(hs_chapter=ch,n_products=len(g),spans_new_chapters=len(counts),
                         dominant_share=float(counts.iloc[0]/len(g))))
        assignments.append(dict(chapter=ch,community=dominant(g.new_section)))
    pd.DataFrame(frag).to_csv(out/f'chapter_fragmentation_{side}.csv',index=False)
    ass=pd.DataFrame(assignments); table,mapping=contingency(ass,k_sections)
    table.to_csv(out/f'hierarchy_majority_contingency_{side}.csv')
    mapping.to_csv(out/f'hierarchy_majority_mapping_{side}.csv',index=False)
    ass.to_csv(out/f'hierarchy_majority_assignments_{side}.csv',index=False)
    rows=[]
    official=np.array([list(HS_SECTION_LABELS).index(s) for s in lab.hs_section])
    for yi,y in enumerate(labels['years']):
        cross=np.zeros((k_sections,21))
        np.add.at(cross,(new_sec,official),volumes[yi])
        for c in range(k_sections):
            total=cross[c].sum()
            rows.append(dict(year=y,new_section=c,divergence=1-cross[c].max()/total if total>0 else np.nan))
    pd.DataFrame(rows).to_csv(out/f'yearly_divergence_{side}.csv',index=False)
    return lab


def run(cfg):
    prepared=Path(cfg['out_dir'])/'prepared'; out=Path(cfg['out_dir'])/'communities'
    labels=json.loads((prepared/'labels.json').read_text())
    settings={k:cfg[k] for k in ('k_chapter','k_section','seed','spectral_n_init','official_spectral_n_init',
                                  'snapshot_year','leiden_knn','leiden_resolutions','random_ari_trials')}
    identity=stage_identity(cfg,'communities',['core.py','communities.py','taxonomy.py'],settings)
    bind_manifest(out,identity)
    if (out/'COMPLETE').exists(): log('Communities complete; nothing to recompute.'); return
    a=np.load(prepared/'pooled_W.npy',mmap_mode='r',allow_pickle=False)
    volumes=np.load(prepared/'product_year_volume.npy',allow_pickle=False)
    evaluation=[]; jobs=n_jobs(); spectral_threads=min(jobs,8)
    for side in ('export','import'):
        log(f'Product similarity: {side}')
        scache=out/'cache'/side; scache.mkdir(parents=True,exist_ok=True)
        sf=out/f'S_product_{side}.npy'
        if sf.exists(): s=np.load(sf,allow_pickle=False)
        else:
            p=row_normalize(a if side=='export' else a.transpose(0,2,1))
            with threadpool_limits(limits=1): s=pairwise(p,jobs=jobs,cache=scache)
            atomic_npy(sf,s); del p
        with threadpool_limits(limits=spectral_threads):
            ch=spectral(s,cfg['k_chapter'],cfg['seed'],cfg['spectral_n_init'])
        ac=aggregate_tensor(a,ch,cfg['k_chapter'])
        pc=row_normalize(ac if side=='export' else ac.transpose(0,2,1))
        sc=pairwise(pc,jobs=jobs)
        with threadpool_limits(limits=spectral_threads):
            sec_ch=spectral(sc,cfg['k_section'],cfg['seed'],cfg['spectral_n_init'])
        sec=sec_ch[ch]
        lab=hierarchy_outputs(labels,ch,sec,volumes,out,side,cfg['k_section'])
        atomic_npy(out/f'S_new_chapter_{side}.npy',sc)
        pd.DataFrame(dict(new_chapter=range(cfg['k_chapter']),new_section=sec_ch)).to_csv(out/f'nesting_{side}.csv',index=False)
        save_gephi(s,labels['products'],ch,volumes.sum(axis=0),out/'gephi',f'HS6_{side}',.0005)
        save_gephi(sc,[f'NC{x+1}' for x in range(cfg['k_chapter'])],sec_ch,ac.sum(axis=(1,2)),out/'gephi',f'new_chapter_{side}',.05)
        ll,sweep=leiden_benchmark(s,cfg['leiden_knn'],cfg['leiden_resolutions'],cfg['seed'])
        sweep.to_csv(out/f'leiden_sweep_{side}.csv',index=False)
        with threadpool_limits(limits=spectral_threads):
            fair=spectral(s,len(set(ll)),cfg['seed'],cfg['spectral_n_init'])
        pd.DataFrame(dict(product=labels['products'],leiden=ll,spectral_at_leiden_k=fair)).to_csv(out/f'benchmark_labels_{side}.csv',index=False)
        vectors={'HS_chapter':lab.hs_chapter,'HS_section':lab.hs_section,'spectral_chapter':ch,
                 'spectral_section':sec,'Leiden':ll,'spectral_at_Leiden_k':fair}
        names=list(vectors)
        ari=pd.DataFrame([[adjusted_rand_score(vectors[x],vectors[y]) for y in names] for x in names],index=names,columns=names)
        ari.to_csv(out/f'ari_matrix_{side}.csv')
        for level,pred,ref,k in [('chapter',ch,lab.hs_chapter,cfg['k_chapter']),('section',sec,lab.hs_section,cfg['k_section'])]:
            evaluation.append(dict(side=side,level=level,spectral=adjusted_rand_score(pred,ref),
                leiden=adjusted_rand_score(ll,ref),leiden_k=len(set(ll)),
                spectral_at_leiden_k=adjusted_rand_score(fair,ref),
                ours_vs_leiden=adjusted_rand_score(pred,ll),random_p95=random_ari(ref,k,cfg['random_ari_trials'],cfg['seed'])))
        del s,ac,pc,sc
        log(f'Hierarchy: {side} done')
    pd.DataFrame(evaluation).to_csv(out/'table1_recomputed.csv',index=False)
    official_chapters(cfg,prepared,labels,out/'official_chapters_2010',jobs,spectral_threads)
    atomic_json(out/'COMPLETE',identity); log('Communities complete.')


def official_chapters(cfg,prepared,labels,out,jobs,threads):
    """Main Fig 6 / SI Fig 8 only. NEVER used for main Fig 7 / SI Fig 9."""
    out.mkdir(parents=True,exist_ok=True)
    a=chapter_tensor(load_year(prepared,cfg['snapshot_year']),labels)
    rows=[]
    for side in ('export','import'):
        s=pairwise(row_normalize(a if side=='export' else a.transpose(0,2,1)),jobs=jobs)
        with threadpool_limits(limits=threads):
            lab=spectral(s,cfg['k_section'],cfg['seed'],cfg['official_spectral_n_init'])
        atomic_npy(out/f'S_chapter_{side}.npy',s)
        pd.DataFrame(dict(chapter=labels['chapters'],community=lab)).to_csv(out/f'labels_{side}.csv',index=False)
        for fraction in (.025,.05,.10):
            suffix='' if fraction==.05 else f'_top{fraction:g}'
            save_gephi(s,labels['chapters'],lab,a.sum(axis=(1,2)),out/'gephi',f'chapter_{side}{suffix}',fraction,
                       node_names=[HS_CHAPTER_LABELS[c] for c in labels['chapters']])
            iu=np.triu_indices(len(s),1); keep=int(np.ceil(fraction*len(iu[0])))
            order=np.lexsort((iu[1],iu[0],-s[iu]))[:keep]
            sparse=np.zeros_like(s); sparse[iu[0][order],iu[1][order]]=s[iu][order]; sparse+=sparse.T
            # A separate sensitivity experiment, not the main dense-affinity clustering.
            with threadpool_limits(limits=threads):
                alternative=spectral(sparse,cfg['k_section'],cfg['seed'],cfg['official_spectral_n_init'])
            pd.DataFrame(dict(chapter=labels['chapters'],community=alternative)).to_csv(out/f'threshold_labels_{side}_{fraction:g}.csv',index=False)
            rows.append(dict(side=side,kept_fraction=fraction,edges=keep,all_nodes=len(s),
                             nonisolated_nodes=int(np.count_nonzero(sparse.sum(axis=1))),
                             ari_sparse_vs_full=adjusted_rand_score(lab,alternative)))
    pd.DataFrame(rows).to_csv(out/'threshold_sensitivity.csv',index=False)
    atomic_json(out/'definition.json',dict(reference='snapshot',year=cfg['snapshot_year'],
        clustering='full affinity spectral; threshold display only in main figure',
        sensitivity='separate spectral reclustering of thresholded graphs',
        main_fig7_source='NOT this branch; hierarchy_majority_contingency_export.csv'))
