#!/usr/bin/env python3
"""CPU study of the post-projection guard, independent of device timing.

The first QR and right seed use NumPy. The projection uses seven signed
digits. Rounded, tiled FP32 products approximate CUBE. The small R factors
use FP64 DGESDD so this experiment isolates the QR contribution.
"""
import argparse
import gzip
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.linalg import svd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmark_balance import cases_from_csv, make_input
from benchmark_aspect import accuracy, reference, sha
from check_guarded_qr import check_factors, synthetic, KINDS
from reference_projection import project


def gram(x):
    if (x.ndim!=2 or x.shape[1]!=64 or x.dtype!=np.float32 or
            not 128<=len(x)<=8192 or len(x)%64):
        raise ValueError('expected a complete tall FP32 panel')
    tiles=x.reshape(-1,64,64)
    g=tiles.transpose(0,2,1)@tiles
    count=len(g)
    while count>1:
        keep=(count+1)//2
        g[:count-keep]+=g[keep:count]
        count=keep
    return g[0]


def factor(x):
    g=gram(x)
    e=np.eye(64,dtype='f4')
    d=g.diagonal().copy()
    for i,norm in enumerate(d):
        pivot=g[i,i]
        if not (np.float32(1e-26)<norm<np.float32(1e20) and norm/np.float32(128)<pivot<=norm):
            return None,None,dict(decision=2,pivot=i)
        inv=np.float32(1)/np.sqrt(pivot)
        g[i]*=inv
        g[i,:i]=0
        e[i]*=inv
        coef=g[i,i+1:,None]
        g[i+1:]-=coef*g[i]
        e[i+1:]-=coef*e[i]
    measure=float(np.sum(e*e*d))
    if not 32<=measure<=256:
        return None,None,dict(decision=3,measure=measure if math.isfinite(measure) else None)
    return x@e.T,g,dict(decision=1,measure=measure)


def audit(inputs,history):
    if len(inputs)!=len(set(r['case_id'] for r in inputs)):
        raise ValueError('duplicate records')
    for record in inputs:
        i=record['case_id']
        p=history[i]
        if (record['case']!=p['case'] or record['input_sha256']!=p['input_sha256'] or
            record['scope']!='cpu_qr_only' or record['source']!=sha(Path(__file__)) or
            any(record[k]!=int(p['source_row'][k]) for k in ('m','n','cond_exp','seed'))):
            raise ValueError(f'wrong input for {i}')
        d=record['guard']['decision']
        if d not in (1,2,3) or (d!=1 and record['householder']!=record['guarded']):
            raise ValueError(f'invalid guard for {i}')
        for k in ('householder','guarded'):
            v=record[k]
            if (not all(math.isfinite(z) and z>=0 for z in v.values()) or
                max(v['s_max'],v['u_orth'],v['v_orth'],v['reconstruction'])>5e-5 or
                v['uv_sign_mismatches'] or v['uv_matched']!=64 or v['s_mean']>v['s_max'] or
                v['u_mean']>v['u_max']):
                raise ValueError(f'invalid numerical record {i}/{k}')
        if any(not 0<=v<2e-5 for v in record['panel'].values()):
            raise ValueError(f'invalid QR record {i}')


def run(case,row,a,history):
    i,m,n,c,seed=(int(row[k]) for k in ('case_id','m','n','cond_exp','seed'))
    if n!=64 or not 128<=m<=8192 or m%64:
        raise ValueError('projected QR study requires a tall, aligned 64-column input')
    with tempfile.TemporaryDirectory(prefix='svd-guard-cpu-') as td:
        folder=Path(td)
        make_input(case,folder,a.generator,None)
        source=sha(folder/'A_batch.bin')
        if source!=history[i]['input_sha256']:
            raise ValueError(f'wrong historical matrix {i}')
        ref=reference(folder,m,n)
    x=ref[0].astype('f4')
    scale=np.float32(math.ldexp(1.,min(127,math.frexp(float(np.abs(x).max()))[1])))
    x/=scale
    v=np.linalg.qr(np.linalg.qr(x,mode='r').T)[0]
    t=project(v,x.T)
    qr=np.linalg.qr(t)
    q,r,guard=factor(t)
    if guard['decision']!=1:
        q,r=qr
    residual=check_factors(t,r,q,guard['decision']==1)
    wide=t.astype('f8')
    normalized=wide/np.linalg.norm(wide,axis=0)
    stats=dict(case=case,case_id=i,m=m,n=n,cond_exp=c,seed=seed,
               scope='cpu_qr_only',source=sha(Path(__file__)),input_sha256=source,
               generator=sha(a.generator),scaled_condition=float(np.linalg.cond(normalized)),
               guard=guard,panel=residual)
    for method,(basis,upper) in [('householder',qr),('guarded',(q,r))]:
        j,s,wt=svd(upper.astype('f8'),full_matrices=False,lapack_driver='gesdd')
        u=basis@j.astype('f4')
        vt=(wt.astype('f4').astype('f8')@v.T.astype('f8')).astype('f4')
        stats[method]=accuracy(ref,s.astype('f4')*scale,u,vt)
    return stats


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('generator','csv','history','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--case-ids',nargs='+',type=int)
    p.add_argument('--parts',type=int,default=1)
    p.add_argument('--part',type=int,default=0)
    a=p.parse_args()
    if not 0<=a.part<a.parts:
        p.error('invalid partition')
    with gzip.open(a.history,'rt') as f:
        history={int(r['source_row']['case_id']):r for r in map(json.loads,f)}
    selected=a.case_ids or sorted(i for i,r in history.items()
                                  if int(r['source_row']['n'])==64 and int(r['source_row']['m'])>64)
    a.out.mkdir(parents=True,exist_ok=True)
    for kind,want in KINDS.items():
        if factor(synthetic(kind,192))[2]['decision']!=want:
            raise ValueError(f'wrong decision on {kind}')
    for case,row in cases_from_csv(a.csv,selected[a.part::a.parts]):
        target=a.out/(str(row['case_id'])+'.json')
        data=json.loads(target.read_text()) if target.exists() else run(case,row,a,history)
        audit([data],history)
        if data['generator']!=sha(a.generator):
            raise ValueError('different input generator')
        print(case,data['guard']['decision'],data['guarded']['s_max'],data['guarded']['u_max'],flush=True)
        if not target.exists():
            tmp=target.with_suffix('.part')
            tmp.write_text(json.dumps(data,allow_nan=False,sort_keys=True)+'\n')
            tmp.replace(target)


if __name__=='__main__':
    main()
