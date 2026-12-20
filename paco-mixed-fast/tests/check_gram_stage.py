#!/usr/bin/env python3
"""Cross a block version change, a cache hit and convergence in the complete mixed kernel."""
import argparse
import csv
import json
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace

import numpy as np

from benchmark_aspect import accuracy, raw, reference, sha
from check_camodel import simulate


def coupled_rows(b, width):
    # Four blocks. The first and second round of every sweep use matchings
    # (01,23) and (02,13), followed by (03,12). Mixing nonconsecutive rows
    # leaves an opportunity to reuse a diagonal after an intervening round.
    n=4*b
    x=np.eye(n,width,dtype=np.float32)
    x[2*b+3,b-1]=0.13
    x[4*b-2,b-1]=-0.31
    x[3*b+2,2*b+3]=0.022
    x*=np.geomspace(1.,0.01,n).astype('f4')[:,None]
    return x


def check(a,b,bin_path,kind):
    name=f'{kind}_b{b}_k{a.width}'
    n=4*b
    print('checking',name,flush=True)
    with tempfile.TemporaryDirectory(prefix='svd-gram-stage-') as tmp:
        data=Path(tmp)
        x=coupled_rows(b,a.width)
        x.tofile(data/'A_batch.bin')
        np.eye(n,dtype='f4').tofile(data/'init.bin')
        ref=reference(data,n,a.width)
        params=['stage',n,a.width,b,1,1]
        result=simulate(SimpleNamespace(binary=bin_path,timeout=a.timeout),data,a.out,name,params)
        text=(a.out/(name+'.log')).read_text()
        sweeps=int(re.search(r'^sweeps=(\d+)$',text,re.M)[1])
        count={}
        profile=data/'stage_probe.csv'
        if kind=='cache':
            if 'diagonal_cache=1' not in text or not profile.is_file():
                raise ValueError('use a diagnostic build with Gram reuse enabled')
            with profile.open() as f:
                cores=[row for row in csv.DictReader(f) if row['actor']=='aic']
            for key in ('gram_job_calls','cross_gram_calls','diagonal_store_pairs','apply_b_job_calls'):
                count[key]=sum(int(row['aic_'+key]) for row in cores)
            if not 0<count['cross_gram_calls']<count['gram_job_calls']:
                raise ValueError('expected both cache hits and full solves')
            if any(int(row['aic_cross_gram_calls']) for row in cores if int(row['sweep'])==0):
                raise ValueError('cache read before warmup')
        elif 'diagonal_cache=1' in text:
            raise ValueError('baseline unexpectedly used cache')
        s=raw(data/'sigma.bin',(n,))
        u=raw(data/'Q.bin',(n,n)).T
        vt=raw(data/'Vt.bin',(n,a.width))
        stats=accuracy(ref,s,u,vt)
        if (not np.all(np.diff(s)<=0) or not np.all(np.isfinite(list(stats.values()))) or
                stats['uv_sign_mismatches'] or max(stats[k] for k in
                ('s_max','u_orth','v_orth','reconstruction'))>5e-5):
            raise ValueError(f'inaccurate output {stats}')
        result.update(scope='simulator_only',rows=sha(data/'A_batch.bin'),binary=sha(bin_path),
                      metrics=stats,sweeps=sweeps,counters=count,
                      outputs={k:sha(data/k) for k in ('sigma.bin','Q.bin','Vt.bin')})
        del s,u,vt
        print(name,sweeps,count,stats['s_max'],result['model_ticks'],flush=True)
        (a.out/(name+'.json')).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline',type=Path)
    p.add_argument('--cache',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--width',type=int,default=1024)
    p.add_argument('--blocks',type=int,nargs='+',choices=[32,64],default=[32,64])
    p.add_argument('--timeout',type=int,default=28800)
    args=p.parse_args()
    if not 1024<=args.width<=8192 or args.width%32 or not (args.baseline or args.cache):
        p.error('supply at least one binary and a multiple of 32 from 1024 through 8192')
    args.out.mkdir(exist_ok=True,parents=True)
    for block in args.blocks:
        a=check(args,block,args.baseline,'baseline') if args.baseline else None
        b=check(args,block,args.cache,'cache') if args.cache else None
        if a and b and any(a[k]!=b[k] for k in ('params','rows','sweeps','outputs')):
            raise ValueError('different Gram results')
