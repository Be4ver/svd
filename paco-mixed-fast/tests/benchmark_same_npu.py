#!/usr/bin/env python3
"""Paired 910B3 controls. No GPU times, host generation or profiling in the measured boundary."""
import argparse
import gzip
import json
import math
import os
from pathlib import Path
from statistics import median
import tempfile
import time

import numpy as np

from balance_guard import matched_group
from benchmark_aspect import accuracy, get_previous, raw, reference
from benchmark_balance import cases_from_csv, make_input, sha
from benchmark_balance_full import Resident
from check_standalone_outputs import factors


def require(value,message):
    if not value:
        raise ValueError(message)


def variants(m,n):
    plans={}
    if m==n:
        # Avoid full m-by-m Q formation on a tall baseline. All square
        # controls return the same thin factors, also on the legacy path.
        for qr in ('off','on'):
            plans['plain_'+qr]=['--precision','fp32','--qr',qr,'--skip-unchanged-pairs']
    plans.update(iterated=['--precision','fp32-iter','--omit-seed'],
                 mixed=['--precision','mixed'],
                 aspect=['--precision','mixed','--preset','aspect'])
    return plans


def inspect(folder,flags,with_u,ref,exit_code):
    a,_,_,_=ref
    m,n=a.shape
    meta=json.loads((folder/'metrics.json').read_bytes())
    precision=flags[flags.index('--precision')+1]
    plain=precision=='fp32'
    qr=(flags[flags.index('--qr')+1]=='on' if plain else True)
    require((meta['rows'],meta['cols'],meta['batch'])==(m,n,1) and meta['precision']==precision
            and meta['compute_u']==meta['compute_vt']==with_u and meta['b_rows']==0
            and not meta['fixed_sweeps'] and meta['qr_preprocess']==qr
            and math.isclose(meta['tolerance'],2.5*2**-23,rel_tol=1e-7),'inconsistent solver settings')
    if plain:
        require(meta['preserve_small_vt'] and meta['qr_row_norm_order']==qr,'wrong FP32 ordering')
    else:
        require(meta['accurate_tail']==(precision=='mixed') and meta['q_layout']=='thin_u'
                and meta['preset']==('aspect' if 'aspect' in flags else 'default'),'wrong preset')
    runs=meta['runs']
    times=meta['stream_ms']
    require(len(times)==len(runs) and all(math.isfinite(t) and t>0 and t==r['total_stream_ms']
            for t,r in zip(times,runs)),'invalid ACL events')
    converged=all(r['stage3_converged'] for r in runs)
    require(bool(runs) and meta['converged']==converged==(exit_code==0),'unexpected convergence')
    result=dict(flags=flags,converged=converged,stream_ms=times,
                sweeps=[r['stage3_sweeps'] for r in runs],
                first_stage_sweeps=[r.get('stage1_sweeps',0) for r in runs],
                qr=meta['qr_preprocess'],row_order=meta['qr_row_norm_order'],
                block=meta.get('stage3_block',meta.get('block')),tol=meta['tolerance'],
                schedule=meta['stage3_pair_schedule'])
    if not converged:
        require(100 in result['sweeps'],'unexpected early failure')
        return result
    require(len(times)==11 and len(set(result['sweeps']))==1,'expected one warm-up and ten stable samples')
    if plain:
        (s,u,vt),hashes=factors(folder,m,n,1,with_u,with_u,False)
        s=s[0]
        if with_u:
            u,vt=u[0],vt[0]
    else:
        files={'sigma.bin'}
        s=raw(folder/'sigma.bin',(n,)).copy()
        u=vt=None
        if with_u:
            files.update(('Q.bin','Vt.bin','Q_order.bin'))
            require(np.array_equal(np.fromfile(folder/'Q_order.bin',np.int32),np.arange(n)),'bad permutation')
            u=raw(folder/'Q.bin',(m,n)).copy()
            vt=raw(folder/'Vt.bin',(n,n)).copy()
        require(files=={f.name for f in folder.glob('*.bin')},'invalid factor set')
        hashes={k:sha(folder/k) for k in sorted(files)}
    require(np.isfinite(s).all() and np.all(s>=0) and np.all(np.diff(s)<=0),'invalid singular values')
    err=accuracy(ref,s,u,vt)
    require(all(math.isfinite(v) for v in err.values()),'nonfinite metrics')
    # Keep inaccurate controls as observations, but explicitly fail the accuracy
    # gate. They must not appear in comparisons that require matched accuracy.
    passes=(err['s_max']<=1e-3 and not err.get('uv_sign_mismatches') and
            all(err.get(key,0)<=5e-5 for key in ('u_orth','v_orth','reconstruction')))
    result.update(output_sha256=hashes,accuracy=err,median_ms=median(times[1:]),passes=passes)
    return result


def solve(worker,log,folder,flags,with_u,ref):
    m,n=ref[0].shape
    with tempfile.TemporaryDirectory(prefix='control-output-') as tmp:
        cmd=[str(worker.path),'1',str(m),str(n),'1','40','100','--repeat','11',
             '--no-b-rot','--compute-vt','on' if with_u else 'off',
             '--tol',str(2.5*2**-23),'--input-dir',str(folder),'--output-dir',tmp,*flags]
        if with_u:
            cmd+=['--compute-u']
        code=0
        try:
            worker.solve(cmd,log)
        except RuntimeError as exc:
            if not str(exc).startswith("failed solve b'DONE 2'"):
                raise
            code=2
        worker.guard.sample()
        worker.guard.verify()
        return inspect(Path(tmp),flags,with_u,ref,code)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('csv','previous','generator','worker','out'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--case-ids',nargs='+',type=int,required=True)
    args=p.parse_args()
    os.umask(0o077)
    previous=get_previous(args.previous)
    worker=Resident(args.worker)
    cases=args.out/'cases'
    cases.mkdir(parents=True,exist_ok=True)
    identity=dict(worker=worker.digest,source=sha(Path(__file__)),generator=sha(args.generator),
                  table=sha(args.csv),prior=sha(args.previous),warmups=1,hot=10,device=1,physical=7,
                  helpers={k:sha(Path(__file__).with_name(k+'.py')) for k in
                           ('benchmark_aspect','check_standalone_outputs','benchmark_balance_full','balance_guard')})
    rows=cases_from_csv(args.csv,args.case_ids)
    with (args.out/'device.log').open('a') as log:
        try:
            for name,row in rows:
                i=int(row['case_id'])
                require(row['suite']=='matrixsize','select matrixsize entries only')
                path=cases/(str(i)+'.json')
                if path.exists():
                    saved=json.loads(path.read_bytes())
                    require(saved['identity']==identity and row==saved['source'] and
                            previous[i]['input_sha256']==saved['input_sha256'],'stale control')
                    continue
                worker.close()
                with tempfile.TemporaryDirectory(prefix='control-input-') as tmp:
                    folder,m,n=make_input(name,Path(tmp),args.generator,None)
                    digest=sha(folder/'A_batch.bin')
                    require(digest==previous[i]['input_sha256'],'historical input mismatch')
                    ref=reference(folder,m,n)
                    plans=variants(m,n)
                    def trial():
                        results={k:{} for k in plans}
                        for j,mode in enumerate(('withU','noU')):
                            labels=list(plans)
                            if (i+j)%2:
                                labels.reverse()
                            for label in labels:
                                print(name,mode,label,file=log,flush=True)
                                results[label][mode]=solve(worker,log,folder,plans[label],j==0,ref)
                        return results
                    result=matched_group(trial,log,worker.close)
                    del ref
                    require(sha(folder/'A_batch.bin')==digest,'input changed')
                    item=dict(identity=identity,source=row,input_sha256=digest,plans=result)
                    temp=path.with_suffix('.tmp')
                    temp.write_text(json.dumps(item,allow_nan=False,sort_keys=True)+'\n')
                    temp.replace(path)
                    print(time.strftime('%T'),name,{k:r['withU'].get('passes') for k,r in result.items()},
                          flush=True)
        finally:
            worker.close()
    blob=b''.join((cases/(r['case_id']+'.json')).read_bytes() for _,r in rows)
    (args.out/'samples.jsonl.gz').write_bytes(gzip.compress(blob,mtime=0))


if __name__=='__main__':
    main()
