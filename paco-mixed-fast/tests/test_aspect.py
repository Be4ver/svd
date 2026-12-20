"""Regression tests for thin QR, post-refresh transforms, tiny input and benchmark contracts."""
from itertools import combinations
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_aspect import OUTPUTS, accuracy, export, inspect, parse_variant, verify_variant
from check_rectangular import verify
from check_refinement import cases as synthetic_pairs
from check_gram_bounds import hits
from profile_aspect import order as launch_order, sequence, read_profile, check_replay
from profile_model import collect_team, summarize
from reference_projection import expand, project
import check_camodel
import check_band
import check_refined_dots
from analyze_aspect_profile import plan
from work_model.spacing import correlations, TOL


class RefinedDotProbe(unittest.TestCase):
    def test_all_selected_and_only_selected(self):
        for d,w in [(32,32),(32,96),(64,320),(64,1056),(128,8000)]:
            x,g,indices=check_refined_dots.vectors(d,w)
            self.assertEqual(len(set(indices)),20)
            result=g.copy()
            for t,i,j in indices:
                result[t,i,j]=result[t,j,i]=x[t,i].astype('f8')@x[t,j].astype('f8')
            _,cancel=check_refined_dots.inspect(x,g,indices,result)
            self.assertLess(cancel,1e-14)
            with self.assertRaises(ValueError):
                check_refined_dots.inspect(x,g,indices,g)
            result[0,0,0]=0
            with self.assertRaises(ValueError):
                check_refined_dots.inspect(x,g,indices,result)
            result[0,0,0]=1
            t,i,j=indices[-1]
            result[t,j,i]+=1
            with self.assertRaises(ValueError):
                check_refined_dots.inspect(x,g,indices,result)

    def test_bad_dimensions(self):
        for d,width in [(32,31),(32,33),(128,960),(16,64),(32,8224)]:
            with self.assertRaises(ValueError):
                check_refined_dots.vectors(d,width)


class ProfileDispatch(unittest.TestCase):
    def test_preset_requires_acknowledgement(self):
        flags=parse_variant('candidate=--preset aspect --tall-qr guarded')[1]
        meta=dict(preset='aspect',tall_qr='guarded')
        verify_variant(meta,flags)
        for k,actual in [('preset','default'),('tall_qr','householder')]:
            with self.assertRaisesRegex(ValueError,k):
                verify_variant(dict(meta,**{k:actual}),flags)

    def test_dispatch_uses_actual_shape(self):
        flags=parse_variant('case=--trace-qr --pair-order finish --band-sweeps 4 --band-layout compact '
                            '--projection-steps 2 --tall-product packed --qr-row-order norm')[1]
        info=dict(rows=320,cols=8000,seed_precision='fp16',
                  stage1_block=16,stage3_block=16,stage1_pair_order='circle',stage3_pair_order='antidiagonal',
                  band_sweeps=4,band_layout='compact',projection_steps=2,tall_product='packed',qr_row_norm_order=True)
        verify_variant(info,flags)
        verify_variant(dict(info,rows=256,stage1_pair_order='xor',stage3_pair_order='xor'),flags)
        verify_variant(dict(info,seed_precision='qr',stage1_pair_order='none'),flags)
        for key in ['qr_row_norm_order','projection_steps','stage1_pair_order','stage3_pair_order',
                    'band_sweeps','band_layout','tall_product']:
            with self.assertRaises(ValueError):
                verify_variant(dict(info,**{key:None}),flags)
        with self.assertRaises(ValueError):
            verify_variant(dict(stage3_pair_schedule='sweep'),['--micro','on'])

    def test_invalid_variant_shape(self):
        for value in ['x=--band-sweeps', 'x=--micro on --micro off', 'x=extra',
                      'x=--tall-seed --trace-qr','x=--trace-qr --no-refresh']:
            with self.assertRaises(ValueError):
                parse_variant(value)

    def test_per_worker_counts(self):
        for jobs in (2,5,10,19,20,21,39,40,41,125,128):
            for schedule in ('balanced','sweep','static'):
                for compact in (True,False):
                    start=0
                    width=max(1,jobs//4)
                    for s in range(6):
                        n=2*width if compact and s<4 else 2*jobs-1
                        observed=[0]*40
                        for r in range(n):
                            shift=start+r if schedule=='balanced' else s if schedule=='sweep' else 0
                            for j in range(jobs):
                                slot=(j+shift*jobs)%40
                                observed[2*(slot%20)+slot//20]+=1
                        self.assertEqual(plan(jobs,s,schedule,4,width,compact),(start,n,observed))
                        start+=n

    def test_growing_prefix(self):
        for jobs in (2,19,20,21,33,40,61,125,128):
            width=max(1,jobs//4)
            expected=[2*max(1,width//d) for d in (8,4,2,1,1,1)]+[2*jobs-1]*2
            for schedule in ('static','balanced','sweep'):
                epoch=0
                for s,count in enumerate(expected):
                    start,n,work=plan(jobs,s,schedule,6,width,True,True)
                    self.assertEqual((start,n,sum(work)),(epoch,count,jobs*count))
                    if schedule=='balanced':
                        self.assertLessEqual(max(work)-min(work),1)
                    epoch+=count
        with self.assertRaises(ValueError):
            plan(125,0,'balanced',6,31,False,True)

    def test_reject_unusable_layout(self):
        for args in [(4,0,'unknown'),(0,0,'balanced'),(4,1,'balanced',2,4,True)]:
            with self.assertRaises(ValueError):
                plan(*args)


class BandChecks(unittest.TestCase):
    def test_one_distant_pair(self):
        for b in (16,32,64):
            x=check_band.late_pivot(b,1024,False).astype('f8')
            gram=x@x.T
            self.assertEqual(np.argwhere(np.triu(gram,1)!=0).tolist(),[[0,3*b+1]])
            self.assertEqual(np.linalg.matrix_rank(gram),4*b)
            self.assertEqual(np.count_nonzero(np.triu(check_band.late_pivot(b,1024,True),1)),0)

    def test_deferred_is_not_converged(self):
        cfg=dict(passes=4,sweeps=6,skips=[3,6,6,6,1,3],identity=False,
                 metrics=dict(s_max=0,u_max=0,v_max=0,u_orth=0,v_orth=0,reconstruction=0,uv_sign_mismatches=0))
        check_band.verify(cfg)
        check_band.verify(dict(cfg,identity=True,sweeps=5,skips=[3,6,6,6,1]))
        check_band.verify(dict(cfg,compact=True,skips=[1,4,4,4,1,1]))
        check_band.verify(dict(cfg,compact=True,identity=True,sweeps=5,skips=[1,4,4,4,1]))
        prof=dict(cfg,compact=True,skips=[1,4,4,4,1,1],fused_skip=True,
                  publish_counts=[7,4,4,4,11,11],compute_counts=[3,0,0,0,5,5])
        check_band.verify(prof)
        with self.assertRaises(ValueError):
            check_band.verify(dict(prof,fused_skip=False))
        check_band.verify(dict(prof,fused_skip=False,publish_counts=[8,8,8,8,12,12]))
        with self.assertRaises(ValueError):
            check_band.verify(dict(cfg,compact=True))
        for wrong in (dict(sweeps=4,skips=[3,6,6,6]),dict(skips=[3,6,6,6,2,3]),
                      dict(cross_counts=[0,1,0,0,0,0])):
            with self.assertRaises(ValueError):
                check_band.verify(dict(cfg,**wrong))

    def test_spacing_matches_direct_pairs(self):
        x=np.random.default_rng(2337).normal(size=(64,64)).astype('f4')
        x[x<1.3]=0
        x+=np.eye(64,dtype='f4')
        expected=correlations(x)
        z=x.astype('f8')
        z=z[np.argsort(-np.linalg.norm(z,axis=1),kind='stable')]
        z/=np.linalg.norm(z,axis=1)[:,None]
        g=np.triu(np.abs(z@z.T),1)
        i,j=np.where(g>TOL)
        gap=np.sort(j-i)
        self.assertEqual(expected['active'],gap.size)
        self.assertEqual(expected['near'],(gap<=8).sum())
        self.assertEqual(expected['far'],(gap>16).sum())
        self.assertEqual(expected['p95'],gap[math.ceil(.95*len(gap))-1])
        self.assertAlmostEqual(expected['squares'],float((g*g).sum()))
        self.assertAlmostEqual(expected['near_squares'],float((np.tril(g,8)**2).sum()))
        with self.assertRaises(ValueError):
            correlations(np.zeros((8,8)))

    def test_variants(self):
        self.assertEqual(parse_variant('bands=--band-sweeps 4 --band-width 3'),
                         ('bands',['--band-sweeps','4','--band-width','3']))
        self.assertEqual(parse_variant('fix=--tall-final polish'),('fix',['--tall-final','polish']))
        self.assertEqual(parse_variant('finish=--pair-order finish'),('finish',['--pair-order','finish']))


def panel_sequence(m,n,width=8):
    """Build blocked products of reflectors H = I + Y^T Z without using LAPACK's Q."""
    rng=np.random.default_rng(m+n)
    for start in range(0,n,width):
        size=n-start
        count=min(size,width)
        y=np.triu(rng.normal(size=(count,m-start)))
        y/=np.linalg.norm(y,axis=1)[:,None]
        t=-2*np.eye(count)
        for j in range(1,count):
            t[:j,j]=-2*t[:j,:j]@(y[:j]@y[j])
        yield start,y,t@y


def compensated(q,a):
    """Emulate the FP32 update sequence exactly, including the safety correction."""
    def split(x):
        part=x*np.float32(4097)
        hi=part-(part-x)
        return hi,x-hi

    qh,ql=split(q)
    ah,al=split(a)
    result=np.zeros_like(q)
    low=np.zeros_like(q)
    for k in range(len(a)):
        prod=q[:,k,None]*a[k]
        err=qh[:,k,None]*ah[k]-prod
        err+=ql[:,k,None]*ah[k]
        err+=qh[:,k,None]*al[k]
        err+=ql[:,k,None]*al[k]
        new=result+prod
        diff=new-result
        low+=err+((result-(new-diff))+(prod-diff))
        result=new
    return result+low


class TestTransforms(unittest.TestCase):
    def test_temporary_probe_outputs_and_stage_counter(self):
        n=8
        x=np.diag(np.arange(n,0,-1,dtype=np.float32))/16
        eye=np.eye(n,dtype=np.float32)
        seen=[]
        def write_input(_case,folder,_generator,_flags):
            x.tofile(folder/'A_batch.bin')
            seen.append(folder)

        def model(_args,data,dest,name,params):
            if params[0]=='qr':
                x.tofile(data/'R.bin')
                eye.tofile(data/'Q.bin')
                (dest/(name+'.log')).write_text('input_preserved=1 aligned_io=0\n')
            else:
                np.diag(x).tofile(data/'sigma.bin')
                (dest/(name+'.log')).write_text('sweeps=3\nreuse_output_norms=1\n')
            return dict(params=params)

        with tempfile.TemporaryDirectory() as d, patch.object(check_camodel,'make_input',write_input), \
                patch.object(check_camodel,'simulate',model), patch.object(check_camodel,'reference',
                    return_value=(x.astype(float),eye,np.diag(x),eye)):
            for mode in ('qr_thin','compact'):
                a=SimpleNamespace(mode=mode,sort=False,no_u=True,no_vt=True,block=16,recover_right=False,
                                  binary=Path(__file__),generator=Path(__file__),out=Path(d),normalized=False)
                with patch('builtins.print'):
                    check_camodel.probe(a,'sample',dict(case_id=1,m=n,n=n))
                result=json.loads((a.out/('1_'+mode+'_0_0_0_16.json')).read_text())
                self.assertFalse(seen[-1].exists())
                if mode=='compact':
                    self.assertTrue(result['reuse_output_norms'])
                    self.assertEqual(result['sweeps'],3)
                    self.assertEqual(result['metrics']['s_max'],0)
                else:
                    self.assertEqual(result['metrics']['reconstruction'],0)
                    self.assertTrue(result['input_preserved'])
                    self.assertFalse(result['aligned_io'])

    def test_compensated_right64(self):
        rng=np.random.default_rng(2408)
        def split(x):
            hi=np.rint(x*np.float32(2048))
            return hi,x*2048-hi

        def dot(x,y):
            t=x[:,None,:]*y[None,:,:]
            while t.shape[-1]>1:
                t=t[:,:,::2]+t[:,:,1::2]
            return t[:,:,0]

        # The two row ranges are disjoint and cover even the boundary at 48.
        starts=[i+min(i,24) for i in range(40)]
        self.assertEqual([k for i,s in enumerate(starts)
                          for k in range(s,s+1+int(i<24))],list(range(64)))
        for _ in range(6):
            a,b=[np.linalg.qr(rng.normal(size=(64,64)))[0].astype('f4') for _ in range(2)]
            for x,y in [(a,b),(a,a),(b,a),(a,np.eye(64,dtype='f4'))]:
                h,l=split(x)
                k,r=split(y)
                first=dot(h,k)
                np.testing.assert_array_equal(first,h.astype(float)@k.astype(float).T)
                z=(first+((dot(h,r)+dot(l,k))+dot(l,r)))*np.float32(2**-22)
                target=x.astype(float)@y.astype(float).T
                self.assertLessEqual(np.max(abs(z-target)),np.max(abs(target.astype('f4')-target))+2e-9)

    def test_packed_integer_product(self):
        rng=np.random.default_rng(2914)
        for m,n in ((33,32),(131,64),(127,96)):
            for cancel in [False,True]:
                a=rng.uniform(-1.,1.,(m,n)).astype('f4')
                v=rng.uniform(-.5,.5,(n,n)).astype('f4')
                if cancel:
                    a[:,1::2]=np.nextafter(-a[:,::2],np.float32(1))
                    v[1::2]=v[::2]
                p=expand(a).transpose(1,0,2).reshape(m,-1)
                q=np.full((7,n,7,n),127,dtype=np.int8)
                for i in range(7):
                    q[i,:,:i]=0
                    q[i,:,i:]=expand(v)[:7-i].transpose(1,0,2)
                # All integer sums fit int32 and are exactly represented in FP64.
                planes=(p.astype(float)@q.reshape(7*n,7*n)).reshape(m,7,n).astype('f4')
                value=planes[:,0].copy()
                for j in range(1,7):
                    value*=np.float32(128.)
                    value+=planes[:,j]
                value*=np.float32(2**-52)
                np.testing.assert_array_equal(value,project(v,a.T))

    def test_packed_transposed_planes(self):
        rng=np.random.default_rng(446)
        for m,n in ((320,64),(192,128)):
            for digits,radix in ((6,256),(7,128)):
                for cancel in (False,True):
                    a=rng.uniform(-1,1,(m,n)).astype('f4')
                    v=rng.uniform(-.5,.5,(n,n)).astype('f4')
                    if cancel:
                        a[:,1::2]=np.nextafter(-a[:,::2],np.float32(1))
                        v[1::2]=v[::2]
                    p=expand(a,digits).transpose(1,0,2).reshape(m,-1)
                    q=np.zeros((digits,n,digits,n),dtype='i1')
                    for i in range(digits):
                        q[i,:,i:]=expand(v,digits)[:digits-i].transpose(1,0,2)
                    # Both transpose flags are set. Each plane is an n-by-m
                    # row-major matrix, contiguous even for the last digit.
                    raw=q.reshape(digits*n,-1).T.astype('f8')@p.T.astype('f8')
                    planes=raw.reshape(digits,n,m).astype('f4')
                    result=planes[0].copy()
                    for layer in planes[1:]:
                        result*=np.float32(radix)
                        result+=layer
                    result*=np.float32(2**-52)
                    self.assertEqual(result.tobytes(),project(v,a.T,digits).T.tobytes())

    def test_replay_order_and_active_region(self):
        for m,n in [(32,8),(32,16),(57,24),(64,64),(130,33)]:
            panels=list(panel_sequence(m,n))
            q=np.eye(m)
            for p,y,z in panels:
                q[:,p:]+=(q[:,p:]@y.T)@z
            d=np.eye(n,m)
            for p,y,z in reversed(panels):
                live=d[p:,p:]
                live+=(live[:,:len(y)]@z[:,:len(y)].T if p==panels[-1][0] else live@z.T)@y
            np.testing.assert_allclose(d.T,q[:,:n],atol=3e-15,rtol=1e-13)
            np.testing.assert_allclose(d@d.T,np.eye(n),atol=4e-15)
            # Direct head update and concurrent projection of the tail.
            # The head need not be stored in W. Each untouched 0 prefix
            # can be left out of a dot regardless of the panel size.
            split=np.eye(n,m)
            for p,y,z in reversed(panels):
                k=len(y)
                head=split[p:p+k,p:]
                tail=split[p+k:,p:]
                np.testing.assert_array_equal(head,np.eye(k,m-p))
                np.testing.assert_array_equal(tail[:,:k],0)
                w=tail[:,k:]@z[:,k:].T
                head+=z[:,:k].T@y
                tail+=w@y
            np.testing.assert_allclose(split,d,atol=3e-15,rtol=1e-13)

    def test_compact_accumulator(self):
        rng=np.random.default_rng(776)
        l=np.linalg.qr(rng.normal(size=(133,17)))[0]
        direct=l.copy()
        acc=np.eye(17)
        j=np.linalg.qr(rng.normal(size=(17,17)))[0]
        order=rng.permutation(17)
        for _ in range(7):
            z=np.linalg.qr(rng.normal(size=(17,17)))[0]
            direct=direct@z
            acc=z.T@acc
            np.testing.assert_allclose(direct@j[order].T,l@(j@acc)[order].T,atol=1e-14)

    def test_direct_right_refresh(self):
        rng=np.random.default_rng(16)
        m,n=253,13
        l0=np.linalg.qr(rng.normal(size=(m,n)))[0]
        vt0=np.linalg.qr(rng.normal(size=(n,n)))[0]
        for kappa in (1e2,1e6,1e8):
            a=((l0*np.geomspace(1,1/kappa,n))@vt0).astype('f4')
            ref=(a,*np.linalg.svd(a.astype('f8'),full_matrices=False))
            for order in (np.arange(m),np.argsort(-np.linalg.norm(a,axis=1))):
                r=np.linalg.qr(a[order],mode='r')
                v=np.linalg.qr(r.T)[0]
                transposed=project(a.T,v)
                np.testing.assert_array_equal(transposed,project(v,a.T).T)
                j,s,ut=np.linalg.svd(transposed.astype('f8'),full_matrices=False)
                stats=accuracy(ref,s,ut.T,j.T@v.T)
                self.assertLess(stats['s_max'],2e-5)
                self.assertLess(stats['u_max'],2e-5)
                self.assertLess(stats['reconstruction'],2e-6)
                # AV=LR and R=J diag(s) W^T. Delaying the short-side
                # product saves it entirely when only s or U is requested.
                l,r2=np.linalg.qr(transposed.T)
                j,s2,wt=np.linalg.svd(r2.astype('f8'),full_matrices=False)
                stats=accuracy(ref,s2,l@j,wt@v.T)
                self.assertLess(stats['s_max'],2e-5)
                self.assertLess(stats['u_max'],2e-5)
                self.assertLess(stats['reconstruction'],2e-6)
                np.testing.assert_allclose((wt@v.T).T,v@wt.T,atol=1e-14)

    def test_small_projection_cancellation(self):
        rng=np.random.default_rng(17)
        for n in (8,16,24,32):
            q=np.linalg.qr(rng.normal(size=(n,n)))[0].astype('f4')
            a=q.T.copy()
            x=compensated(q,a)
            exact=q.astype('f8')@a
            off=~np.eye(n,dtype=bool)
            self.assertLess(np.abs(x-exact)[off].max(),3e-14)
            self.assertLess(np.linalg.norm(x-exact)/math.sqrt(n),7e-8)

    def test_ring_and_tail_coverage(self):
        for n in (8,16,24,32):
            all_pairs=set(combinations(range(n),2))
            rows=list(range(n))
            pairs=[]
            for _ in range(n-1):
                x,y=rows[:n//2],rows[n//2:]
                pairs.extend(tuple(sorted(pair)) for pair in zip(x,y))
                rows=[x[0]]+x[2:]+[y[-1],x[1]]+y[:-1]
            self.assertEqual(rows,list(range(n)))
            self.assertEqual(len(pairs),len(all_pairs))
            self.assertEqual(set(pairs),all_pairs)
            tail={tuple(sorted((i,(i+delta)%n))) for i in range(n) for delta in range(1,n//2+1)}
            self.assertEqual(tail,all_pairs)


class TestSparseRotation(unittest.TestCase):
    def test_three_upper_tiles_at_64_bit_boundaries(self):
        rng=np.random.default_rng(2718)
        for g in (np.ones((128,128),bool),rng.uniform(size=(128,128))<.08):
            g[0,63]=g[0,64]=g[63,64]=g[64,65]=g[126,127]=True
            blocks=np.concatenate((g[:64,:64],g[:64,64:],g[64:,64:]))
            words=np.packbits(blocks,axis=1,bitorder='little').view('<u8').reshape(-1)
            self.assertEqual(len(words),192)
            found=[]
            for i in range(127):
                lo=int(words[i]) & (-1 << (i+1)) if i<63 else 0
                hi=int(words[i+64])
                if i>=64:
                    hi &= -1 << (i-63)
                for bits,offset in ((lo,0),(hi,64)):
                    while bits:
                        found.append((i,offset+(bits&-bits).bit_length()-1))
                        bits &= bits-1
            self.assertEqual(found,list(zip(*np.nonzero(np.triu(g,1)))))

    def test_mixed_simulator_export(self):
        names=['core0.cubecore0','core0.veccore0','core0.veccore1']
        log=''.join(f'{k}  8.00  2.54\n' for k in names)+'Profiling data parse finished\n'
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'counters.csv'
            path.write_bytes(b'instr,pipe,call_count\nBAR,ALL,1\nMOV,SCALAR,8\n')
            inputs={k:path for k in names}
            t=collect_team(log,inputs,1)
            self.assertEqual(len(t['actors']),3)
            self.assertEqual(t['actors'][1]['pipes']['SCALAR'],8)
            with self.assertRaises(ValueError):
                collect_team(log,inputs,2)
            with self.assertRaises(ValueError):
                collect_team(log.replace('2.54','8.54'),inputs,1)

    def test_single_aiv_export(self):
        csv=b'instr,addr,pipe,call_count\nBAR,1,VECTOR,17\nBAR,2,ALL,1\nBAR,4,VECTOR,5\n'
        text='core0.veccore0   117.49   66.15\nProfiling data parse finished\n'
        info=summarize(text,csv)
        self.assertEqual(info['scope'],'simulator_only')
        self.assertEqual(info['model_duration_us'],117.49)
        self.assertEqual(info['counts'],{'VECTOR':{'BAR':22},'ALL':{'BAR':1}})
        with self.assertRaises(ValueError):
            summarize(text+text,csv)
        with self.assertRaises(ValueError):
            summarize('',csv)

    def test_upper_triangle_and_cross_bitmaps(self):
        tol=np.float32(2.5*2**-23)
        for d in (32,64,128):
            n=d//2
            x,grams=synthetic_pairs(d,1024 if d==128 else d)
            for k,g in enumerate(grams):
                diag=np.diag(g)
                limit=tol*np.sqrt(np.abs(diag[:,None]*diag))+1e-30
                if k%2:
                    mask=np.abs(g[:n,n:])>limit[:n,n:]
                else:
                    mask=np.abs(g)>.9*limit
                    self.assertFalse(np.any((~mask)&(np.abs(g)>.99999*limit)))
                width=mask.shape[1]
                encoded=np.packbits(mask,bitorder='little').tobytes()
                found=[]
                for i in range(mask.shape[0]):
                    offset=i*width//8
                    bits=int.from_bytes(encoded[offset:offset+width//8],'little')
                    if k%2==0:
                        bits &= ~((1<<(i+1))-1)
                    while bits:
                        j=(bits&-bits).bit_length()-1
                        found.append((i,j))
                        bits&=bits-1
                self.assertEqual(found,list(zip(*np.nonzero(mask if k%2 else np.triu(mask,1)))))
            # The simulated Gram contains both false positives and real pivots.
            self.assertGreater(np.abs(grams[2][-2,-1]),tol*diag[-1])
            self.assertEqual(x[2,-2]@x[2,-1],0.)
            self.assertLess(x[4,-2]@x[4,-1],0.)

    def test_empty_runs_and_newly_active_pivots(self):
        def sweep(g,n,jump):
            g=g.copy()
            order=np.arange(2*n)
            pivots=[]
            i=0
            while i<n:
                a,b=order[:n],order[n:]
                c=g[np.ix_(a,b)]
                mask=np.abs(c)>2e-5
                if jump and n-i>=3 and mask.sum()<=4:
                    delta=min([n-i]+[(int(y)-int(x))%n for x,y in zip(*np.nonzero(mask))])
                    if delta:
                        order[n:]=np.roll(b,-delta)
                        i+=delta
                        continue
                for v in np.flatnonzero(np.diag(mask)):
                    j,k=int(a[v]),int(b[v])
                    pivots.append((i,j,k))
                    # Mixing two rows can turn an initially inactive pivot on.
                    rot=np.array([[.8,-.6],[.6,.8]])
                    g[[j,k]]=rot@g[[j,k]]
                    g[:,[j,k]]=g[:,[j,k]]@rot.T
                order[n:]=np.roll(b,-1)
                i+=1
            np.testing.assert_array_equal(order,np.arange(2*n))
            return pivots,g
        for n in (16,32):
            for delta in range(n):
                g=np.eye(2*n)
                g[0,n+delta]=g[n+delta,0]=.1
                g[n+delta,n+(delta+1)%n]=g[n+(delta+1)%n,n+delta]=.05
                before,x=sweep(g,n,False)
                after,y=sweep(g,n,True)
                self.assertEqual(before,after)
                np.testing.assert_array_equal(x,y)
                if delta<n-1: self.assertGreater(len(after),1)


class GuardedPanel(unittest.TestCase):
    def test_branch_contract(self):
        from benchmark_aspect import panel_decisions
        meta=dict(rows=64,cols=8000,tall_qr='guarded',left_qr_single_panel=True)
        def check(*choices,**edits):
            rec=dict(meta,**edits)
            rec['runs']=[dict(guarded_qr_status=v) for v in choices]
            return panel_decisions(rec)
        for value in (1,2,3):
            self.assertEqual(check(value,value),[value,value])
            self.assertEqual(check(value,rows=128,cols=64),[value])
        self.assertEqual(check(0,tall_qr='householder'),[0])
        for decisions in ((),(1,2),(2,3),(4,),(0,),(-1,)):
            with self.assertRaises(ValueError):
                check(*decisions)
        for edits in (dict(cols=64),dict(cols=8193),dict(rows=32),
                      dict(tall_qr='householder'),dict(left_qr_single_panel=False)):
            with self.assertRaises(ValueError):
                check(1,**edits)

    def test_pivots_and_inverse(self):
        from check_guarded_qr import synthetic, check_factors, KINDS
        from work_model.projected_qr import factor, gram
        for m in (128,192,320,8000,8192):
            for label in ('random','graded'):
                x=synthetic(label,m)
                q,r,record=factor(x)
                self.assertEqual(record['decision'],1)
                check_factors(x,r,q,True)
                exact=x.astype('f8').T@x.astype('f8')
                self.assertLess(np.linalg.norm(gram(x)-exact)/np.linalg.norm(exact),1e-6)
        for label,want in KINDS.items():
            if want==1:
                continue
            q,r,record=factor(synthetic(label,192))
            self.assertEqual((q,r,record['decision']),(None,None,want))
        for m in (64,129,8256):
            with self.assertRaises(ValueError):
                gram(np.zeros((m,64),'f4'))

    def test_small_column_cannot_hide_in_global_norm(self):
        from check_guarded_qr import synthetic, check_factors
        x=synthetic('graded',192)
        q,r=np.linalg.qr(x.astype('f8'))
        sign=np.sign(r.diagonal())
        q*=sign
        r*=sign[:,None]
        check_factors(x,r,q,True)
        r[:,-1]*=.5
        self.assertLess(np.linalg.norm(q@r-x)/np.linalg.norm(x),1e-7)
        with self.assertRaises(ValueError):
            check_factors(x,r,q,True)


class TestAspectResults(unittest.TestCase):
    def test_wide_outputs_and_timing_sources(self):
        m,n=9,35
        s=np.arange(m,0,-1,dtype=np.float32)
        u=np.eye(m,dtype=np.float32)[:,::-1]
        v=np.eye(m,n,dtype=np.float32)
        a=(u*s)@v
        with tempfile.TemporaryDirectory() as tmp:
            for mode,(left,right) in OUTPUTS.items():
                target=Path(tmp)/mode
                target.mkdir()
                a.tofile(target/'A_batch.bin')
                s.tofile(target/'sigma.bin')
                if left: u.tofile(target/'Q.bin')
                if right:
                    v.tofile(target/'Vt.bin')
                    (a if left else s[:,None]*v).tofile(target/'B_rot.bin')
                if left or right: np.arange(m,dtype='i4').tofile(target/'Q_order.bin')
                metrics=dict(precision='mixed',rows=m,cols=n,batch=1,qr_preprocess=True,
                             compute_u=left,compute_vt=right,b_rows=m if right else 0,
                             accurate_tail=True,converged=True,transpose_input=True,
                             qr_row_norm_order=True,qr_q_form='thin',seed_precision='qr',stage3_pair_schedule='sweep',
                             projection_steps=1,compact_left_basis=False,algorithm='triangular_vlow',
                             stream_ms=[0.],runs=[dict(stage3_converged=True,stage3_sweeps=4,total_stream_ms=0.)])
                (target/'metrics.json').write_text(json.dumps(metrics))
                result=verify(target,a,(a,u,s,v),mode,True,True,1)
                self.assertNotIn('device_ms',result)
                self.assertEqual(result['accuracy']['s_max'],0.)
                with self.assertRaises(ValueError):
                    verify(target,a,(a,u,s,v),mode,True,False,1)

    def test_diagnostic_launch_order(self):
        self.assertEqual(launch_order(dict(algorithm='triangular_vlow',stage3_pair_schedule='aiv_ring')),
                         ('mp_micro',['jacobi64']))
        meta=dict(algorithm='triangular_vlow',refresh_side='right',refresh_after=1,
                  projection_steps=3,tall_final='qr',seed_precision='fp16')
        self.assertEqual(launch_order(meta)[1],['input_qr','seed','basis_qr_1','right_qr',
                                                'left_qr','basis_qr_2','basis_qr_3','jacobi'])
        direct=dict(meta,tall_final='direct',projection_steps=1,seed_precision='qr')
        self.assertEqual(launch_order(direct)[1],['input_qr','right_qr','jacobi'])
        ring=dict(direct,tall_final='factor',tall_product='packed',stage3_pair_schedule='aiv_ring')
        self.assertEqual(launch_order(ring,'qr'),('blocked_jacobi_fused',['input_qr','right_qr','left_qr']))
        split=dict(meta,basis_input_transposed=True)
        self.assertEqual(launch_order(split)[1],['input_qr','seed','left_qr','jacobi'])
        self.assertEqual(launch_order(split,'basis'),('mp_basis_qr',
            ['basis_qr_1','right_qr','basis_qr_2','basis_qr_3']))
        split_ring=dict(ring,basis_input_transposed=True)
        self.assertEqual(launch_order(split_ring,'qr')[1],['input_qr','left_qr'])
        self.assertEqual(launch_order(split_ring,'basis'),('mp_basis_qr',['right_qr']))
        panel=dict(split_ring,input_qr_single_panel=True,left_qr_single_panel=True)
        self.assertEqual(launch_order(panel,'qr')[1],[])
        self.assertEqual(launch_order(panel,'panel'),('mp_panel_qr',['input_qr','left_qr']))
        sorted_panel=dict(panel,input_qr_single_panel=False)
        self.assertEqual(launch_order(sorted_panel,'qr')[1],['input_qr'])
        self.assertEqual(launch_order(sorted_panel,'panel')[1],['left_qr'])
        with self.assertRaises(ValueError):
            launch_order(ring,'panel')
        with self.assertRaises(ValueError):
            launch_order(meta,'basis')
        bare=dict(split,seed_precision='none',refresh_side='left')
        self.assertEqual(launch_order(bare)[1],['input_qr','jacobi'])
        self.assertEqual(launch_order(ring,'projection'),('mp_projection',['pack_left','pack_right','merge_digits']))
        self.assertEqual(launch_order(dict(ring,tall_product='packed-columns'),'projection'),
                         ('mp_projection',['pack_left','pack_right','merge_planes']))
        for product in ('stacked','columns'):
            self.assertEqual(launch_order(dict(ring,tall_product=product),'projection'),
                             ('mp_projection',['encode_right','encode_left','merge_planes']))
        self.assertEqual(launch_order(dict(ring,compensated_right64=True),'right'),
                         ('mp_vlow',['right_product64']))
        shared=dict(ring,compensated_right64=True,parallel_tail64=True,rows=320,cols=64)
        self.assertEqual(launch_order(shared,'right'),('mp_vlow',['refine_and_product64']))
        self.assertEqual(launch_order(dict(shared,rows=64,cols=320),'right'),
                         ('mp_vlow',['refine_tail64','right_product64']))
        with self.assertRaises(ValueError):
            launch_order(ring,'right')
        layers=dict(meta,tall_product='layered',refresh_digits=7)
        self.assertEqual(len(launch_order(layers,'projection')[1]),9)
        self.assertEqual(launch_order(dict(algorithm='aiv_givens_compensated')),('mp_micro',['micro']))
        with tempfile.TemporaryDirectory() as td:
            paths=[]
            basic=Path(td)/'OpBasicInfo.csv'
            basic.write_text('Device Id,Block Dim,Task Duration(us)\n1,40,12.5\n')
            counters=Path(td)/'PipeUtilization.csv'
            counters.write_text('aiv_total_cycles,vec_ratio\n'+''.join(f'{2*i},0.25\n' for i in range(40)))
            stats=read_profile(basic,'mp_projection')
            self.assertEqual(stats,read_profile(basic,'mp_vlow'))
            self.assertEqual((stats['aiv_total_cycles'],stats['max_aiv_total_cycles']),(39,78))
            counters.write_text('aiv_total_cycles\n23\n')
            with self.assertRaises(ValueError):
                read_profile(basic,'mp_projection')
            for i in (10,9,11):
                p=Path(td)/f'OPPROF_20261219/launch_{i}/OpBasicInfo.csv'
                p.parent.mkdir(parents=True)
                p.write_text('Device Id\n1\n')
                paths.append(p)
            self.assertEqual(sequence(paths),[paths[1],paths[0],paths[2]])
            for p,i in zip(paths,(123,789,567)):
                p.write_text(f'Task Id\n{i}\n')
            self.assertEqual(sequence(paths),[paths[0],paths[2],paths[1]])

    def test_variants(self):
        self.assertEqual(parse_variant('direct=--tall-final direct'),('direct',['--tall-final','direct']))
        self.assertEqual(parse_variant('single=--tall-product packed'),('single',['--tall-product','packed']))
        for option in ('--compute-u','--tol','--no-refresh','--output-dir','--fixed-sweeps'):
            with self.assertRaises(ValueError):
                parse_variant('test='+option)

    def test_gram_work_bounds(self):
        rng=np.random.default_rng(72)
        for nb in (4,8,32,64,128):
            p=nb//2
            epochs=np.zeros(nb,dtype=int)
            checked={}
            for sweep in range(1,10):
                g=a=h=0
                for rnd in range(nb-1):
                    e=(sweep-1)*(nb-1)+rnd
                    for i in range(nb):
                        j=i^(rnd+1)
                        if i>=j: continue
                        key=(i,j)
                        version=(epochs[i],epochs[j])
                        if checked.get(key)==version: continue
                        g+=1
                        if sweep>1 and rnd>0 and max(version)<e: h+=1
                        if rng.random()<1-sweep/9:
                            a+=1
                            epochs[i]=epochs[j]=e+1
                            checked.pop(key,None)
                        else:
                            checked[key]=version
                low,high=hits((nb-1)*p,g,a,p,sweep)
                self.assertTrue(low<=h<=high)

    def test_replay_path_and_tsqr_order(self):
        metrics=dict(algorithm='triangular_vlow',seed_precision='qr',projection_steps=1,
                     stage3_pair_schedule='balanced',refresh_side='right',refresh_after=1,
                     tsqr_leaves=2,basis_input_transposed=True,tall_final='factor',
                     runs=[dict(stage1_sweeps=0,stage3_sweeps=9,guarded_qr_status=1)])
        normal=dict(metrics=metrics)
        kernel,stages=launch_order(metrics)
        self.assertEqual(kernel,'blocked_jacobi_fused')
        self.assertEqual(stages,['input_qr_leaf_0','input_qr_leaf_1','input_qr_root',
                                 'left_qr_leaf_0','left_qr_leaf_1','left_qr_root','jacobi'])
        self.assertEqual(launch_order(metrics,'basis'),('mp_basis_qr',['right_qr']))
        line='run=0 seed=0 projections=1 high=9 converged=1 stream_ms=1000.33\n'
        check_replay(line*3,normal,metrics)
        for bad in ('',line+line.replace('high=9','high=8')+line,line.replace('converged=1','converged=0')):
            with self.assertRaises(ValueError):
                check_replay(bad,normal,metrics)
        with self.assertRaises(ValueError):
            check_replay(line,normal,dict(metrics,runs=[dict(metrics['runs'][0],guarded_qr_status=2)]))

    def test_full_cluster_uses_subspace(self):
        u=np.eye(12,8)
        vt=np.eye(8)
        turn=vt[::-1]
        s=np.ones(8)
        ref=(u,u,s,vt)
        ok=accuracy(ref,s,u@turn,turn.T)
        self.assertEqual(ok['cluster_size'],8)
        self.assertEqual(ok['u_subspace_rms'],0)
        self.assertEqual(ok['reconstruction'],0)
        self.assertNotIn('u_max',ok)
        self.assertNotIn('v_mean',ok)
        # Comparing U^T U alone would miss a component outside range(A).
        wrong=accuracy(ref,s,np.roll(u,1,axis=0),None)
        self.assertEqual(wrong['u_orth'],0)
        self.assertAlmostEqual(wrong['u_subspace_rms'],1/math.sqrt(8))

    def test_tiny_vector_sign_error(self):
        # Independently matched directions and a small global residual
        # alone cannot detect a flipped sign in the last singular triplet.
        u=np.eye(12,10)
        s=np.geomspace(1.,1e-8,10)
        vt=np.eye(10)
        ref=u*s,u,s,vt
        bad=vt.copy()
        bad[-1]*=-1
        wrong=accuracy(ref,s,u,bad)
        self.assertLess(wrong['reconstruction'],3e-8)
        self.assertEqual(wrong['v_max'],0.)
        self.assertEqual(wrong['uv_matched'],10)
        self.assertEqual(wrong['uv_sign_mismatches'],1)
        self.assertEqual(wrong['av_tail_max'],2.)
        self.assertAlmostEqual(wrong['atu_tail_norm_a'],2e-8)
        self.assertLess(wrong['rounded_ref_av_tail_max'],1e-7)
        right=accuracy(ref,s,-u,-vt)
        self.assertEqual(right['uv_sign_mismatches'],0)
        self.assertEqual(right['av_tail_max'],0.)
        self.assertNotIn('uv_sign_mismatches',accuracy(ref,s,u,None))

    def test_timing_and_signs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            data=root/'in'
            data.mkdir()
            m,n=11,8
            u=np.eye(m,n)
            v=np.eye(n)
            s=np.arange(n,0,-1,dtype='f4')
            a=u*s
            a.astype('f4').tofile(data/'A_batch.bin')
            for mode,(want_u,want_vt) in OUTPUTS.items():
                out=root/mode
                out.mkdir()
                s.tofile(out/'sigma.bin')
                if want_u: (-u).astype('f4').tofile(out/'Q.bin')
                if want_vt: (-v).astype('f4').tofile(out/'Vt.bin')
                if want_u or want_vt:
                    np.arange(n,dtype='i4').tofile(out/'Q_order.bin')
                times=[7.,1.,1.2,1.1]
                metrics=dict(precision='mixed',rows=m,cols=n,batch=1,qr_preprocess=True,
                             compute_u=want_u,compute_vt=want_vt,b_rows=0,accurate_tail=True,
                             converged=True,tolerance=2.5*2**-23,stream_ms=times,
                             runs=[dict(stage1_sweeps=1,stage3_sweeps=2,stage3_converged=True,
                                        total_stream_ms=x,operator_wall_ms=2*x) for x in times])
                path=out/'metrics.json'
                path.write_text(json.dumps(metrics))
                result,_=inspect(data,out,m,n,mode,103,len(times),(a,u,s,v))
                self.assertEqual(result['device_ms'],1.1)
                self.assertNotIn('operator_wall_ms',result['metrics']['runs'][0])
                self.assertEqual(result['accuracy']['s_max'],0)
                self.assertEqual('u_max' in result['accuracy'],want_u)
                if want_u: self.assertEqual(result['accuracy']['u_max'],0)
                if want_vt: self.assertEqual(result['accuracy']['v_max'],0)
                if want_u and want_vt:
                    self.assertEqual(result['accuracy']['av_tail_max'],0)
                    self.assertEqual(result['accuracy']['atu_tail_max'],0)
                for key,val in (('cols',99),('tolerance',1e-4),('converged',False),('qr_preprocess',False)):
                    path.write_text(json.dumps(dict(metrics,**{key:val})))
                    with self.assertRaises(ValueError):
                        inspect(data,out,m,n,mode,103,len(times),None)

    def test_fixed_seed_does_not_compare_other_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'cases').mkdir()
            row=dict(case_id='1',time_withU_ms='4',seed='77')
            sample=dict(device_ms=2,metrics={'runs':[{'stage3_sweeps':3}]*4},accuracy={})
            for diagnostic in (False,True):
                if diagnostic: row['diagnostic_seed']='fixed'
                record=dict(source_row=row,variants={'auto':{'withU':sample}})
                (root/'cases/1.json').write_text(json.dumps(record))
                line=export(root,[('case',row)],{})[0]
                self.assertEqual(line['npu_auto_withU_ms'],2)
                self.assertEqual('time_withU_ms' in line,not diagnostic)
                self.assertEqual('speedup_auto_withU' in line,not diagnostic)
                if not diagnostic: self.assertEqual(line['speedup_auto_withU'],2.0)


if __name__=='__main__':
    unittest.main()
