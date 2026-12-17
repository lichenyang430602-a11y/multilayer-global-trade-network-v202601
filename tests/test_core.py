"""Small deterministic tests; no BACI data, no real manuscript values as targets."""
import json
import os
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from gtn.core import row_normalize,row_distances,js_walk,pairwise,pagerank,loo_impacts
from gtn.data import normalise_int,map_ids,compact,layer_matrix,chapter_tensor
from gtn.influence import ranks,one_layer,save_scores
from gtn.fitness import from_rca
from gtn.communities import contingency,dominant,spectral
from gtn.temporal import series,permutation_null
from gtn.util import stage_lock


def dense_pr(w):
    n=len(w); p=row_normalize(w); dangling=w.sum(axis=1)==0; x=np.full(n,1/n)
    for _ in range(10000):
        z=.85*(p.T@x+x[dangling].sum()/n)+.15/n
        if np.abs(z-x).sum()<1e-14: return z/z.sum()
        x=z
    raise RuntimeError('reference convergence')


class Tests(unittest.TestCase):
    def test_normalization_zero(self):
        a=np.array([[0.,0.],[4.,2.]]); p=row_normalize(a)
        np.testing.assert_array_equal(p[0],[0,0]); np.testing.assert_allclose(p[1],[2/3,1/3])
    def test_zero_distance(self):
        z=np.zeros((2,2)); self.assertEqual(js_walk(z,z),1)
    def test_zero_probability(self):
        p=np.array([[.25,.75],[1.,0.]]); z=np.zeros((2,2))
        np.testing.assert_allclose(row_distances(p,z),np.sqrt(.5))
    def test_disjoint(self):
        p=np.array([[1.,0.],[1.,0.]]); q=1-p
        self.assertAlmostEqual(js_walk(p,q),0)
    def test_js_symmetric(self):
        a=row_normalize(np.array([[1.,2.],[0.,0.]])); b=np.eye(2)
        self.assertAlmostEqual(js_walk(a,b),js_walk(b,a))
    def test_js_scale(self):
        a=np.array([[3.,7.],[5.,6.]])
        self.assertAlmostEqual(js_walk(row_normalize(a),row_normalize(a*17)),1)
    def test_global_node_denominator(self):
        p=np.array([[1.,0.],[0.,1.]]);q=1-p
        pp=np.zeros((4,4)); qq=pp.copy(); pp[:2,:2]=p;qq[:2,:2]=q
        self.assertAlmostEqual(1-js_walk(pp,qq),(1-js_walk(p,q))/2)
    def test_pairwise_checkpoint(self):
        a=np.stack([np.eye(3),np.roll(np.eye(3),1,axis=1),np.zeros((3,3))])
        with tempfile.TemporaryDirectory() as d:
            s=pairwise(a,2,Path(d),chunk=1); r=pairwise(a,1,Path(d),chunk=1)
            np.testing.assert_array_equal(s,r); np.testing.assert_allclose(s,s.T)
            np.testing.assert_allclose(np.diag(s),1)
    def test_pr_dense_reference(self):
        rng=np.random.default_rng(10)
        for n in (2,5,12):
            w=rng.random((n,n))*(rng.random((n,n))<.2)
            np.testing.assert_allclose(pagerank(w),dense_pr(w),atol=2e-12,rtol=0)
    def test_pr_empty(self):
        np.testing.assert_allclose(pagerank(np.zeros((5,5))),.2)
    def test_pr_self_loops(self):
        w=np.diag([4.,1.,7.]);np.testing.assert_allclose(pagerank(w),1/3)
    def test_pr_nonconvergence(self):
        with self.assertRaises(RuntimeError): pagerank(np.array([[0.,1.],[0.,0.]]),max_iter=1)
    def test_loo_isolate_reference(self):
        rng=np.random.default_rng(4);w=rng.random((9,9))*(rng.random((9,9))<.25)
        w[-1]=0;w[:,-1]=0; original=w.copy(); base=dense_pr(w);reference=[]
        for i in range(len(w)):
            a=w.copy();a[i]=0;a[:,i]=0;diff=np.abs(base-dense_pr(a));diff[i]=0;reference.append(diff.sum()/8)
        np.testing.assert_allclose(loo_impacts(w),reference,atol=2e-12,rtol=0)
        np.testing.assert_array_equal(w,original); self.assertEqual(loo_impacts(w)[-1],0)
    def test_loo_global_vs_local(self):
        w=np.array([[0.,3.,1.],[1.,0.,0.],[1.,2.,0.]])
        padded=np.zeros((4,4));padded[:3,:3]=w
        self.assertGreater(np.max(np.abs(loo_impacts(padded)[:3]-loo_impacts(w))),1e-6)
    def test_loo_dynamic_range(self):
        w=np.array([[1e12,1.,1e-8],[4.,0.,.01],[0.,10.,0.]])
        out=loo_impacts(w);base=dense_pr(w)
        for i in range(3):
            a=w.copy();a[i]=0;a[:,i]=0;d=np.abs(base-dense_pr(a));d[i]=0
            self.assertAlmostEqual(out[i],d.sum()/2,places=11)
    def test_product_codes(self):
        for v in (' 190219.000 ',190219,190219.,'019021'):
            self.assertIsInstance(normalise_int(v),int)
        with self.assertRaises(ValueError): normalise_int('9999AA')
    def test_unknown_id(self):
        with self.assertRaises(ValueError): map_ids(np.array([1,9]),np.array([1,2]),'nodes')
    def test_compact_duplicates(self):
        d,n=compact(np.array([1,1,7],np.uint64),np.array([2.,5.,3.]),2,2)
        self.assertEqual(n,1); self.assertEqual(layer_matrix(d,0,2)[0,1],7)
        self.assertEqual(layer_matrix(d,1,2)[1,1],3)
    def test_chapter_sum(self):
        d,_=compact(np.array([1,7],np.uint64),np.array([2.,3.]),2,2)
        labels={'products':['010001','010002'],'nodes':[1,2],'chapters':['01'],'chapter_of_product':[0,0]}
        np.testing.assert_allclose(chapter_tensor(d,labels)[0],layer_matrix(d,0,2)+layer_matrix(d,1,2))
    def test_pooled_not_mean_profiles(self):
        a=np.array([[[9.,1.],[0.,0.]],[[0.,1.],[0.,0.]]])
        self.assertGreater(np.max(np.abs(row_normalize(a.sum(0))-row_normalize(a).mean(0))),.1)
        np.testing.assert_allclose(row_normalize(a.sum(0)),row_normalize(a.mean(0)))
    def test_temporal_domains(self):
        a=np.array([[[0.,1.],[1.,0.]],[[0.,2.],[1.,0.]],[[1.,1.],[0.,0.]]])
        s=series(a); self.assertTrue(np.isnan(s['yoy'][0])); self.assertTrue(np.isnan(s['initial'][0]));self.assertTrue(np.isnan(s['final'][-1]))
        self.assertEqual(s['yoy'][1],1)
    def test_permutation_reproducibility(self):
        a=np.array([np.eye(3),np.zeros((3,3)),np.roll(np.eye(3),1,axis=1)])
        f,x=permutation_null(a,[1995,1996,1997],20,0);g,y=permutation_null(a,[1995,1996,1997],20,0)
        np.testing.assert_array_equal(x,y); self.assertEqual(len(f),4)
    def test_rank_zero_and_nan(self):
        s=pd.DataFrame({1995:[np.nan]*3,1996:[3.,3.,0.]});r=ranks(s)
        self.assertTrue(r[1995].isna().all()); self.assertEqual(r[1996].tolist(),[1,1,3])
    def test_layer_orientation_and_shock(self):
        w=np.array([[0.,3.,1.],[1.,0.,0.],[1.,2.,0.]]);z=np.zeros_like(w)
        r=one_layer(w,z,.85,1e-12,10000)
        np.testing.assert_allclose(r[:,0],loo_impacts(w));np.testing.assert_allclose(r[:,1],loo_impacts(w.T))
        np.testing.assert_allclose(r[:,2:4],np.sqrt(.5))
        np.testing.assert_allclose(r[:,4],w.sum(1));np.testing.assert_allclose(r[:,5],w.sum(0))
    def test_contingency_empty_columns(self):
        a=pd.DataFrame({'chapter':['01','02','29'],'community':[0,0,2]});t,m=contingency(a,4)
        self.assertEqual(t.shape,(21,4)); self.assertEqual(t.to_numpy().sum(),3)
        self.assertEqual(m.original_community.tolist(),[0,2,1,3])
    def test_majority_tie(self): self.assertEqual(dominant([3,2,3,2]),2)
    def test_spectral_sizes(self):
        s=np.eye(5)+.1
        self.assertEqual(len(set(spectral(s,2))),2)
        np.testing.assert_array_equal(spectral(s,1),np.zeros(5))
    def test_fitness_original_recurrence(self):
        m=np.array([[1,0,1],[1,1,1],[0,1,0]],float);f=np.ones(3);q=np.ones(3)
        for _ in range(12):
            nf=m@q;nq=1/(m.T@(1/f));f=nf/nf.mean();q=nq/nq.mean()
        output,_,_,_=from_rca(m,12)
        np.testing.assert_allclose(output,f,rtol=2e-12,atol=1e-12)
    def test_fitness_zeros_restored(self):
        m=np.array([[1,1],[0,0],[0,1]],bool); f,_,_,_=from_rca(m,10)
        self.assertEqual(f[1],0); self.assertTrue(np.isfinite(f).all())
    def test_cumulative_keeps_zero_years(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);pd.DataFrame({'country_code':[1,2],'country_iso3':['A','B']}).to_csv(d/'meta.csv',index=False)
            scores=np.zeros((3,2,8));scores[:,0,0]=[.0006,0,0];scores[:,1,0]=[.0003]*3
            save_scores(scores,{'nodes':[1,2],'years':[1995,1996,1997]},d/'tables',{'country_metadata':str(d/'meta.csv')})
            c=pd.read_csv(d/'tables'/'cumulative_scores.csv'); b=c[(c.side=='export')&(c.metric=='baseline')].set_index('econ_baci')
            self.assertGreater(b.loc[2,'cumulative_score'],b.loc[1,'cumulative_score'])
            sh=pd.read_csv(d/'tables'/'score_export_shocked_by_baci.csv');self.assertTrue(sh['1995'].isna().all())
    def test_stage_lock(self):
        with tempfile.TemporaryDirectory() as d:
            with stage_lock(d,'a'):
                with self.assertRaises(RuntimeError):
                    with stage_lock(d,'a'): pass

if __name__=='__main__': unittest.main()
