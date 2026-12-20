#!/usr/bin/env python3
"""Isolate digit truncation and summation errors. No hardware timing."""
import argparse
import gzip
import json
import math
from pathlib import Path
import sys
import tempfile

import numpy as np
from scipy.linalg import svd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmark_aspect import accuracy, reference, sha
from benchmark_balance import cases_from_csv, make_input
from reference_projection import project
import reference_projection


def grid(history):
    out=[]
    for i,r in history.items():
        m,n=(int(r['source_row'][key]) for key in ('m','n'))
        if n in (64,320) or (n in (576,832,1088,2112,4160,8000) and m in (n,8000)):
            out.append(i)
    return sorted(out)


def verify(row,prior):
    if (row['scope']!='cpu_projection_only' or row['case']!=prior['case']
            or row['input_sha256']!=prior['input_sha256'] or row['source']!=sha(Path(__file__))
            or row['digits_source']!=sha(Path(reference_projection.__file__))
            or any(row[k]!=int(prior['source_row'][k]) for k in ('m','n','case_id','cond_exp','seed'))):
        raise ValueError('inconsistent projection record')
    for d in ('six','seven'):
        p=row[d]
        if (not all(0<=v<math.inf for v in p.values()) or p['s_mean']>p['s_max']
                or p['u_mean']>p['u_max'] or p['uv_sign_mismatches']
                or max(p[k] for k in ('u_orth','v_orth','reconstruction','project_relative'))>5e-5):
            raise ValueError('failed projection comparison '+row['case']+' '+d)


def projected(a,left,basis,ref,scale,square,d):
    # The operands and scale are identical across both digit counts.
    # Use FP64 orthogonal factorizations after projection to isolate its error.
    result=project(a,left,d)
    exact=left.astype('f8').T@a.astype('f8')
    diff=exact-result
    relative=float(np.linalg.norm(diff)/np.linalg.norm(exact))
    peak=float(np.max(np.abs(diff)))
    del diff,exact
    u,s,vt=svd(result.astype('f8'),full_matrices=False,lapack_driver='gesdd',overwrite_a=True)
    if square:
        u=basis.astype('f8')@u
    else:
        vt=vt@basis.T.astype('f8')
    return dict(accuracy(ref,s.astype('f4')*scale,u.astype('f4'),vt.astype('f4')),
                project_relative=relative,project_peak=peak)


def solve(case,r,a,prior):
    record={k:int(r[k]) for k in ('m','n','case_id','cond_exp','seed')}
    m,n=record['m'],record['n']
    with tempfile.TemporaryDirectory(prefix='svd-digits-') as folder:
        data=Path(folder)
        make_input(case,data,a.generator,None)
        digest=sha(data/'A_batch.bin')
        if digest!=prior['input_sha256']:
            raise ValueError('matrix differs from recorded input '+case)
        ref=reference(data,m,n)
    scale=np.float32(math.ldexp(1.,math.frexp(float(np.abs(ref[0]).max()))[1]))
    x=ref[0].astype('f4')/scale
    right=np.linalg.qr(np.linalg.qr(x,mode='r').T)[0]
    if m==n:
        basis=np.linalg.qr(x@right)[0]
        args=(x,basis,basis)
    else:
        args=(right,x.T,right)
    record.update(scope='cpu_projection_only',case=case,input_sha256=digest,
                  source=sha(Path(__file__)),digits_source=sha(Path(reference_projection.__file__)),
                  generator=sha(a.generator),side='left' if m==n else 'right')
    for d,key in [(7,'seven'),(6,'six')]:
        record[key]=projected(*args,ref,scale,m==n,d)
    return record


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('csv','generator','history','out'):
        p.add_argument('--'+key,required=True,type=Path)
    p.add_argument('--case-ids',type=int,nargs='+')
    p.add_argument('--min-order',type=int,default=1)
    p.add_argument('--max-order',type=int,default=8192)
    p.add_argument('--parts',type=int,default=1)
    p.add_argument('--part',type=int,default=0)
    a=p.parse_args()
    if not 0<=a.part<a.parts:
        p.error('invalid partition')
    with gzip.open(a.history,'rt') as f:
        history={int(r['source_row']['case_id']):r for r in map(json.loads,f)}
    selected=[i for i in a.case_ids or grid(history)
              if a.min_order<=int(history[i]['source_row']['n'])<=a.max_order]
    a.out.mkdir(parents=True,exist_ok=True)
    for case,r in cases_from_csv(a.csv,selected[a.part::a.parts]):
        i=int(r['case_id'])
        target=a.out/(str(i)+'.json')
        record=json.loads(target.read_text()) if target.exists() else solve(case,r,a,history[i])
        verify(record,history[i])
        if record['generator']!=sha(a.generator):
            raise ValueError('wrong generator')
        if not target.exists():
            target.write_text(json.dumps(record,allow_nan=False)+'\n')
        print(case,*(record[k]['s_max'] for k in ('seven','six')),
              *(record[k]['u_max'] for k in ('seven','six')),flush=True)


if __name__=='__main__':
    main()
