#!/usr/bin/env python3
"""Measure mixed SVD with matched inputs. Each case owns only temporary matrix files."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import csv
import gzip
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import re
import shlex
from statistics import median
import tempfile
import time

import numpy as np

from balance_guard import matched_group
from balance_table import repeats
from benchmark_balance import cases_from_csv, sha
from benchmark_balance_full import Resident, configure_cpu, generate, residual

OUTPUTS = {'withU': (True, True), 'noU': (False, False),
           'U': (True, False), 'Vt': (False, True)}


def parse_variant(value):
    name, _, text = value.partition('=')
    if not re.fullmatch(r'[\w][\w.-]*', name):
        raise ValueError('invalid variant label')
    args = shlex.split(text)
    tuning = {'--preset','--qr-row-order','--qr-q','--left-basis','--tall-seed','--tall-final','--tall-product','--tall-qr','--micro',
              '--projection-steps','--refresh-after','--mp-fp32-block','--mp-fp16-block','--tsqr-leaf-rows','--square-tiles','--square-stripes',
              '--pair-schedule','--pair-order','--diag-local-sweeps','--trace-qr','--band-sweeps','--band-width','--band-layout'}
    requested=set()
    pos=0
    while pos<len(args):
        option=args[pos]
        if option not in tuning or option in requested:
            raise ValueError('unknown or repeated tuning option '+option)
        requested.add(option)
        pos+=1
        if option=='--trace-qr':
            continue
        if pos==len(args) or args[pos].startswith('-'):
            raise ValueError('missing value for '+option)
        pos+=1
    return name, args


def verify_variant(meta, flags):
    """Reject silent fallbacks before recording a result for an explicit option."""
    it=iter(flags)
    requested={k:next(it) for k in it if k!='--trace-qr'}
    def expect(key,value):
        if meta.get(key)!=value:
            raise ValueError(f'dispatch mismatch for {key}: expected {value}, got {meta.get(key)}')

    for option,key in [('--preset','preset'),('--tall-seed','seed_precision'),('--tall-product','tall_product'),
                       ('--tall-qr','tall_qr'),('--tall-final','tall_final'),('--band-layout','band_layout')]:
        if requested.get(option,'auto')!='auto':
            expect(key,requested[option])
    for option,key in [('--projection-steps','projection_steps'),('--refresh-after','refresh_after'),
                       ('--tsqr-leaf-rows','tsqr_leaf_rows'),
                       ('--band-sweeps','band_sweeps'),('--band-width','band_width'),
                       ('--mp-fp16-block','stage1_block'),('--mp-fp32-block','stage3_block')]:
        if requested.get(option,'auto')!='auto':
            expect(key,int(requested[option]))
    if '--square-tiles' in requested:
        tiles=int(requested['--square-tiles'])
        n=meta['rows']
        if tiles not in (3,4) or n!=meta['cols'] or n%(64*tiles) or not 0<n<=4096*tiles:
            raise ValueError('invalid tiled square geometry')
        expect('square_tiles',tiles)
        expect('local_qr_per_factor',tiles*(tiles-1)//2)
        expect('tsqr_leaf_rows',0)
        expect('qr_preprocess',True)
        expect('qr_row_norm_order',False)
        expect('basis_input_transposed',False)
        expect('stage3_reuse_output_norms',True)
        expect('b_rows',0)
    if '--square-stripes' in requested:
        expect('square_stripes',int(requested['--square-stripes']))
        expect('square_tiles',4)
        expect('refresh_after',1)
        expect('square_tile_storage',True)
    if requested.get('--qr-row-order','auto')!='auto':
        expect('qr_row_norm_order',requested['--qr-row-order']=='norm')
    if requested.get('--micro','auto')!='auto':
        if (meta['stage3_pair_schedule']=='aiv_ring')!=(requested['--micro']=='on'):
            raise ValueError('single-AIV selection did not match request')
    order=requested.get('--pair-order','auto')
    if order!='auto':
        n=min(meta['rows'],meta['cols'])
        for stage in ('stage1','stage3'):
            if stage=='stage1' and meta['seed_precision'] in ('none','qr'):
                expect('stage1_pair_order','none')
                continue
            b=meta[stage+'_block']
            nb=2*((n+2*b-1)//(2*b))
            anti=order=='anti' or (order=='finish' and stage=='stage3')
            expect(stage+'_pair_order','xor' if not nb&(nb-1) else 'antidiagonal' if anti else 'circle')


def get_previous(path):
    if not path:
        return {}
    records = {}
    with gzip.open(path, 'rt') as f:
        for line in f:
            r = json.loads(line)
            ix = int(r['source_row']['case_id'])
            data = dict(input_sha256=r['input_sha256'])
            for mode in ['withU', 'noU']:
                t = next(x for x in r[mode] if x['variant']=='candidate')
                data[mode] = dict(ms=median(t['ms'][1:]), sweeps=t['sweeps'][1],
                                  hashes=t['output_sha256'])
            records[ix] = data
    return records


def raw(path, shape):
    if path.stat().st_size != 4*math.prod(shape):
        raise ValueError(f'wrong output shape for {path.name}')
    return np.memmap(path, dtype=np.float32, shape=shape, mode='r')


def reference(data, m, n):
    from scipy.linalg import svd
    a = raw(data/'A_batch.bin', (m, n)).astype(np.float64)
    u, s, vt = svd(a, full_matrices=False, lapack_driver='gesdd')
    if s[-1] <= 0:
        raise ValueError('relative errors require a full-rank reference')
    return a, u, s, vt


def accuracy(ref, s, u, vt):
    a, ur, sr, vtr = ref
    n = len(sr)
    e = np.abs(s.astype(np.float64)-sr)/sr
    result = dict(s_mean=float(e.mean()), s_max=float(e.max()), s_worst=int(e.argmax()+1),
                  s_min=float(s[-1]), s_min_ref=float(sr[-1]), s_tail_error=float(e[-1]),
                  actual_cond=float(sr[0]/sr[-1]))
    if u is not None:
        u = u.astype(np.float64)
        left_dot = np.einsum('ij,ij->j', u, ur)
        left_signs = np.where(left_dot < 0, -1., 1.)
        errors = np.linalg.norm(u*left_signs-ur, axis=0)/np.linalg.norm(ur, axis=0)
        result.update(u_mean=float(errors.mean()), u_max=float(errors.max()),
                      u_worst=int(errors.argmax()+1),
                      u_orth=float(np.linalg.norm(u.T@u-np.eye(n))/math.sqrt(n)))
    if vt is not None:
        vt = vt.astype(np.float64)
        right_dot = np.einsum('ij,ij->i', vt, vtr)
        signs = np.where(right_dot < 0, -1., 1.)
        errors = np.linalg.norm(vt*signs[:,None]-vtr, axis=1)/np.linalg.norm(vtr,axis=1)
        result.update(v_mean=float(errors.mean()), v_max=float(errors.max()),
                      v_worst=int(errors.argmax()+1),
                      v_orth=float(np.linalg.norm(vt@vt.T-np.eye(n))/math.sqrt(n)))
    if vt is not None and u is not None:
        # Independent sign alignment can hide a sign error in a tiny triplet.
        # Check the original relation for directions matched unambiguously.
        aligned = (np.abs(left_dot)>.9) & (np.abs(right_dot)>.9)
        result.update(reconstruction=float(np.linalg.norm((u*s)@vt-a)/np.linalg.norm(a)),
                      uv_sign_mismatches=int(np.count_nonzero(aligned & (left_signs!=signs))),
                      uv_matched=int(aligned.sum()))
        # A small global residual can hide a poor tail direction. Check
        # both singular-vector equations with the original joint signs.
        tail=slice(max(0,n-8),n)
        result['tail_count']=n-tail.start
        # Quantizing even a DGESDD vector amplifies its equation residual
        # by up to the condition number when dividing by a tiny sigma.
        # Report that comparison on the same FP32 input and the scale of A.
        f32=lambda x:x.astype(np.float32).astype(np.float64)
        for prefix,left,values,right in (
                ('',u[:,tail],s[tail],vt[tail].T),
                ('rounded_ref_',f32(ur[:,tail]),f32(sr[tail]),f32(vtr[tail]).T)):
            for name,err in (('av',a@right-left*values),('atu',a.T@left-right*values)):
                r=np.linalg.norm(err,axis=0)
                result[prefix+name+'_tail_max']=float((r/sr[tail]).max())
                result[prefix+name+'_tail_norm_a']=float(r.max()/sr[0])
    # For a requested condition number of one the FP32 rounding noise
    # splits a repeated spectrum. Comparing individual DGESDD columns
    # would penalize a valid rotation of the entire singular subspace.
    if n>1 and sr[0]-sr[-1] <= 8*np.finfo(np.float32).eps*sr[0]:
        for side in ('u','v'):
            for key in ('mean','max','worst'):
                result.pop(side+'_'+key,None)
        result['cluster_size']=n
        if u is not None:
            result['u_subspace_rms']=float(np.linalg.norm(u-ur@(ur.T@u))/math.sqrt(n))
        if vt is not None:
            result['v_subspace_rms']=float(np.linalg.norm(vt-(vt@vtr.T)@vtr)/math.sqrt(n))
    return result


def panel_decisions(metrics):
    """A single input has one decision, independent of requested output factors."""
    decisions=[run.get('guarded_qr_status',0) for run in metrics['runs']]
    guarded=metrics.get('tall_qr')=='guarded'
    if len(set(decisions))!=1 or decisions[0] not in ((1,2,3) if guarded else (0,)):
        raise ValueError('inconsistent guarded QR decision')
    if guarded:
        m,n=sorted((metrics['rows'],metrics['cols']))
        if m!=64 or n<=m or n%64 or n>8192 or not metrics.get('left_qr_single_panel'):
            raise ValueError('guarded QR requires a single aligned 64-column panel')
    return decisions


def inspect(data, dest, m, n, mode, idx, trials, ref):
    metrics = json.loads((dest/'metrics.json').read_text())
    want_u, want_vt = OUTPUTS[mode]
    if (metrics['compute_u'], metrics['compute_vt'], metrics['b_rows']) != (want_u, want_vt, 0):
        raise ValueError('output flags differ')
    if (metrics['precision']!='mixed' or not metrics['converged'] or
            (metrics['rows'],metrics['cols'],metrics['batch'])!=(m,n,1) or
            not metrics['accurate_tail'] or metrics.get('fixed_sweeps',False) or
            not metrics.get('qr_preprocess',True) or
            not math.isclose(metrics['tolerance'], 2.5*2**-23, rel_tol=1e-7)):
        raise ValueError('incorrect solver settings or failure to converge')
    times = metrics['stream_ms']
    runs = metrics['runs']
    panel_decisions(metrics)
    if len(times)!=trials or len(runs)!=trials or not all(math.isfinite(t) and t>0 for t in times):
        raise ValueError('missing or invalid device times')
    if (len({(r['stage1_sweeps'],r['stage3_sweeps'],r.get('refined_tail_rows',0)) for r in runs}) != 1 or
            any(r['stage3_sweeps']<=metrics.get('band_sweeps',0) for r in runs) or
            not all(r['stage3_converged'] and r['total_stream_ms']==t for r,t in zip(runs,times))):
        raise ValueError('inconsistent repeat')
    files = {'sigma.bin'}
    if want_u or want_vt:
        files.add('Q_order.bin')
        if not np.array_equal(np.fromfile(dest/'Q_order.bin',np.int32),np.arange(n)):
            raise ValueError('wrong order')
    if want_u:
        files.add('Q.bin')
    if want_vt:
        files.add('Vt.bin')
    if {p.name for p in dest.glob('*.bin')} != files:
        raise ValueError('unexpected factor set')
    s = raw(dest/'sigma.bin',(n,))
    u = raw(dest/'Q.bin',(m,n)) if want_u else None
    vt = raw(dest/'Vt.bin',(n,n)) if want_vt else None
    if not np.all(np.isfinite(s)) or np.any(np.diff(s)>0) or s[-1]<=0:
        raise ValueError('invalid spectrum')
    if not all(np.isfinite(x).all() for x in (u,vt) if x is not None):
        raise ValueError('nonfinite singular vectors')
    stats = {}
    if want_u and want_vt:
        probe = residual(data,dest,m,n,idx)
        if not math.isfinite(probe) or probe>5e-5:
            raise ValueError(f'probe residual {probe} on {idx}')
        stats['probe_residual'] = probe
    if ref is not None:
        stats.update(accuracy(ref,s,u,vt))
        if not all(math.isfinite(x) for x in stats.values()):
            raise ValueError('nonfinite validation result')
        if (stats['s_max']>1e-3 or stats.get('uv_sign_mismatches',0) or
                any(stats.get(k,0)>5e-5 for k in ('u_orth','v_orth','reconstruction',
                                                  'u_subspace_rms','v_subspace_rms'))):
            raise ValueError(f'failed reference validation on {idx}: {stats}')
    # The worker's device measurement ends before any output readback or FP64 checks.
    metrics.pop('stream_ms')
    for r in runs:
        r.pop('operator_wall_ms',None)
    return dict(device_ms=median(times[1:]) if trials>1 else None,metrics=metrics,accuracy=stats,
                output_sha256={k:sha(dest/k) for k in sorted(files)}), s.copy()


def evaluate(item, worker, log, variants, modes, warm_samples, ref, previous, before=None):
    case, row, data, digest = item
    idx, m, n = [int(row[k]) for k in ('case_id','m','n')]
    runs = (warm_samples+1) if warm_samples else repeats(m,n)
    if previous and digest != previous[idx]['input_sha256']:
        raise ValueError('regenerated input mismatch '+case)
    record = dict(case=case, source_row=row, input_sha256=digest, variants={})
    spectrum = {}
    decisions = {}
    last = None
    for i,mode in enumerate(modes):
        want_u,want_vt = OUTPUTS[mode]
        ordered = list(variants)
        if (hashlib.sha256(case.encode()).digest()[0]+i)%2:
            ordered.reverse()
        for name in ordered:
            active = before if name=='original' and before is not None else worker
            if last and active is not last:
                last.close()
            last = active
            with tempfile.TemporaryDirectory(prefix='svd-solve-') as tmp:
                dest = Path(tmp)
                args = [str(active.path),'1',str(m),str(n),'1','40','100','--precision','mixed',
                        '--input-dir',str(data),'--output-dir',tmp,'--repeat',str(runs),
                        '--compute-vt','on' if want_vt else 'off','--no-b-rot']
                if want_u:
                    args += ['--compute-u']
                args += variants[name]
                print(idx,mode,name, file=log,flush=True)
                active.solve(args,log)
                trial, s = inspect(data,dest,m,n,mode,idx,runs,ref)
                verify_variant(trial['metrics'],variants[name])
                choice=panel_decisions(trial['metrics'])[0]
                if decisions.setdefault(name,choice)!=choice:
                    raise ValueError(f'guarded QR decision depends on output mode for {idx} {name}')
                active.guard.sample()
                active.guard.verify()
                if name in spectrum:
                    rel = float(np.max(np.abs(s.astype(float)-spectrum[name])/np.maximum(spectrum[name],1e-35)))
                    if rel>1e-5:
                        raise ValueError(f'sigma disagreement between output modes on {idx} {name}: {rel}')
                    trial['sigma_mode_rel'] = rel
                else:
                    spectrum[name] = s
                record['variants'].setdefault(name,{})[mode] = trial
    return record

def export(out, rows, previous):
    data = []
    with gzip.open(out/'trials.jsonl.gz','wt',encoding='utf-8') as f:
        for _,row in rows:
            path = out/'cases'/(row['case_id']+'.json')
            record = json.loads(path.read_text())
            if record['source_row']!=row:
                raise ValueError('source changed')
            f.write(json.dumps(record,allow_nan=False,separators=(',',':'))+'\n')
            i = int(row['case_id'])
            line = row.copy()
            if 'diagnostic_seed' in row:
                # The original case's GPU time belongs to a different matrix.
                line = {k:v for k,v in line.items() if k in
                        ('case_id','batch','m','n','cond','cond_exp','seed','dtype','diagnostic_seed')}
            for name,items in record['variants'].items():
                for mode,t in items.items():
                    prefix = name+'_'+mode
                    ms = t['device_ms']
                    line['npu_'+prefix+'_ms']=ms
                    if mode in ('withU','noU') and 'diagnostic_seed' not in row:
                        gpu=float(row['time_'+mode+'_ms'])
                        if not (math.isfinite(gpu) and gpu>0):
                            raise ValueError('invalid GPU time')
                        line['speedup_'+prefix]=gpu/ms
                        if previous:
                            line['previous_'+mode+'_ms']=previous[i][mode]['ms']
                            line['previous_over_'+prefix]=previous[i][mode]['ms']/ms
                            line['identical_'+prefix]=int(previous[i][mode]['hashes']==t['output_sha256'])
                    meta=t['metrics']
                    for key in ('algorithm','preset','qr_preprocess','qr_row_norm_order','qr_q_form','compact_left_basis','seed_precision',
                            'stage3_block','stage3_pair_schedule','non_dyadic_pair_order','rotate_short_pair_slots',
                            'stage1_pair_order','stage3_pair_order','refresh_digits','refresh_radix','refresh_digit_scale',
                            'stage1_interleave_pairs','stage3_interleave_pairs',
                            'stage3_reuse_gram','compact_pair_cache','fused_skip','row_generations',
                            'trim_refinement','projection_steps',
                            'tall_final','tall_product','tall_qr','compensated_right64','persistent_right_basis','tsqr_leaf_rows','tsqr_leaves',
                            'parallel_tail64','basis_q_form','basis_input_transposed','basis_in_place',
                            'stream_wy_enabled','input_qr_single_panel','left_qr_single_panel','input_qr_aligned_io',
                            'basis_qr_aligned_io','left_qr_aligned_io','band_sweeps','band_width','band_layout',
                            'seed_reuse_output_norms','stage3_reuse_output_norms','fused_output_scale'):
                        line[prefix+'_'+key]=meta.get(key,'')
                    line[prefix+'_sweeps']=meta['runs'][0]['stage3_sweeps']
                    line[prefix+'_refined_tail_rows']=meta['runs'][0].get('refined_tail_rows',0)
                    line[prefix+'_guarded_qr_status']=meta['runs'][0].get('guarded_qr_status',0)
                    line[prefix+'_samples']=len(meta['runs'])-1
                    for key,x in t['accuracy'].items():
                        line[prefix+'_'+key]=x
            data.append(line)
    fields=list(dict.fromkeys(k for line in data for k in line))
    with (out/'gpu_vs_npu.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fields,lineterminator='\n')
        writer.writeheader()
        writer.writerows(data)
    return data


def run(a, rows, variants, previous):
    ctx=mp.get_context('spawn')
    worker=Resident(a.worker)
    before=Resident(a.original) if a.original else None
    def close():
        worker.close()
        if before: before.close()

    cases=a.out/'cases'
    cases.mkdir(parents=True,exist_ok=True)
    manifest=a.out/'manifest.json'
    identity=dict(worker=worker.digest,original=before.digest if before else None,
                  csv=sha(a.csv),generator=sha(a.generator),trials=sha(a.previous) if a.previous else None,
                  variants=variants,modes=a.modes,hot=a.hot,reference=a.reference,threads=a.threads,
                  common_seed=a.common_seed,reference_ids=sorted(a.reference_ids),
                  scripts={n:sha(Path(__file__).with_name(n+'.py')) for n in (
                      'benchmark_aspect','benchmark_balance_full','balance_guard','benchmark_balance','balance_table')})
    if manifest.exists() and json.loads(manifest.read_text())!=identity:
        raise ValueError('checkpoint configuration changed')
    manifest.write_text(json.dumps(identity,indent=2)+'\n')
    pending=[(c,r) for c,r in rows if not (cases/(r['case_id']+'.json')).exists()]
    pending.sort(key=lambda p:tuple(int(p[1][k]) for k in ('m','n','case_id')))
    queue=iter(pending)
    total=len(rows)-len(pending)
    print('resume',total,'/',len(rows),flush=True)
    if not pending: return
    with tempfile.TemporaryDirectory(prefix='svd-input-') as folder, (a.out/'device.log').open('a') as log, \
            ProcessPoolExecutor(a.workers,mp_context=ctx,initializer=configure_cpu,
                                initargs=(ctx.Value('i',0),a.threads)) as pool:
        active=set()
        def enqueue():
            task=next(queue,None)
            if task:
                active.add(pool.submit(generate,*task,Path(folder),a.generator))
        try:
            for _ in range(a.workers+2): enqueue()
            while active:
                ready,_=wait(active,return_when=FIRST_COMPLETED,timeout=5)
                if not ready: close()
                for f in sorted(ready,key=lambda f:int(f.result()[1]['case_id'])):
                    active.remove(f)
                    item=f.result()
                    _,row,data,_=item
                    m,n=int(row['m']),int(row['n'])
                    ref=None
                    if a.reference=='all' or (a.reference=='small' and n<=64) or int(row['case_id']) in a.reference_ids:
                        if n>=1024: close()
                        ref=reference(data,m,n)
                    record=matched_group(lambda:evaluate(item,worker,log,variants,a.modes,
                                                          a.hot,ref,previous,before),log,close)
                    del ref
                    (data/'A_batch.bin').unlink()
                    data.rmdir()
                    path=cases/(row['case_id']+'.json')
                    path.with_suffix('.tmp').write_text(json.dumps(record,allow_nan=False))
                    path.with_suffix('.tmp').replace(path)
                    total+=1
                    if before or total%24==0: close()
                    if total<=4 or total%16==0 or total==len(rows) or len(rows)<=64:
                        timings={k:[round(v[mode]['device_ms'],5) for mode in a.modes]
                                 for k,v in record['variants'].items()}
                        print(time.strftime('%T'),total,'/',len(rows),item[0],timings,flush=True)
                    enqueue()
        finally:
            close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--csv',type=Path,required=True)
    p.add_argument('--generator',type=Path,required=True)
    p.add_argument('--worker',type=Path,required=True)
    p.add_argument('--original',type=Path,help='also measure the frozen original worker')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--previous',type=Path,help='historical balance/full/trials.jsonl.gz')
    p.add_argument('--case-ids',type=int,nargs='+')
    p.add_argument('--modes',nargs='+',choices=OUTPUTS,default=['withU','noU'])
    p.add_argument('--hot',type=int,default=0,help='timed samples after one warmup, defaults to 3 or 5')
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--threads',type=int,default=8)
    p.add_argument('--variant',action='append',type=parse_variant,help='label=operator arguments')
    p.add_argument('--reference',choices=('all','small','none'),default='small')
    p.add_argument('--reference-ids',nargs='+',type=int,default=[],
                   help='additional case IDs for FP64 validation before deleting each input')
    p.add_argument('--common-seed',type=int,help='diagnostic only, disallows historical timing comparisons')
    a=p.parse_args()
    if (not 0<=a.hot<100 or min(a.workers,a.threads)<1 or
        a.workers*a.threads>len(os.sched_getaffinity(0)) or len(set(a.modes))!=len(a.modes)):
        p.error('invalid sample count, CPU affinity or output selection')
    a.variant=a.variant or [('auto',[])]
    variants=dict(a.variant)
    if len(variants)!=len(a.variant) or 'original' in variants:
        p.error('variant names must be unique, original is reserved')
    if a.original: variants['original']=[]
    os.environ.update(OPENBLAS_NUM_THREADS=str(a.threads), OMP_NUM_THREADS=str(a.threads))
    inputs=cases_from_csv(a.csv,a.case_ids)
    if set(a.reference_ids).difference(int(row['case_id']) for _,row in inputs):
        p.error('extra reference IDs must be selected batch-one cases')
    if a.common_seed is not None:
        if a.common_seed<0 or a.previous:
            p.error('common seed requires a nonnegative value and no previous trials')
        for i,(case,row) in enumerate(inputs):
            inputs[i]=(case.rsplit('_',1)[0]+'_'+str(a.common_seed),dict(row,seed=str(a.common_seed),diagnostic_seed='fixed'))
    previous=get_previous(a.previous)
    run(a,inputs,variants,previous)
    data=export(a.out,inputs,previous)
    print('verified',len(data),'rows',flush=True)


if __name__=='__main__':
    main()
