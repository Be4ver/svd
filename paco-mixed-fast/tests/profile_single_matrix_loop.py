#!/usr/bin/env python3
"""Contrast per-AIV sequential and grouped micro SVD on a complete input.

Accept a verified grouped record. Run the same parameter list with grouping
disabled twice. The two sequential outputs must be byte identical before
exporting counters. The grouped reference is a separate algorithm variant.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import tempfile

import numpy as np

from benchmark_balance import sha
from benchmark_micro_batch import require, read_f32
from check_camodel import simulate
from check_full_batch import distribution
from profile_full_batch import export


def replay(a,r,x,name,profile):
    b,n,_=x.shape
    cmd=['graph',n,n,b,40,100,'--precision','mixed','--preset','aspect',
         '--compute-u','--compute-vt','on','--no-b-rot','--input-dir','.','--output-dir','.']
    require(cmd==r['params'],'different launch')
    with tempfile.TemporaryDirectory(prefix='svd-sequential-') as d:
        folder=Path(d)
        src=folder/'A_batch.bin'
        x.tofile(src)
        require(sha(src)==r['input_sha256'],'different input')
        rec=simulate(a,folder,a.out,name,cmd)
        outputs={p.name:sha(p) for p in folder.glob('*.bin') if p!=src}
        meta=json.loads((folder/'metrics.json').read_bytes())
        step,=meta['runs']
        require(sha(src)==r['input_sha256'] and meta['converged'] and meta['batch']==b and
                meta['aic']==0 and meta['aiv']==40 and meta['accurate_tail'] and
                step['converged_matrices']==b and meta['grouped_matrices']==0 and
                set(r['outputs'])==set(outputs) and len(rec['model_ticks'])==1,
                'sequential path required')
        rec.update(sweeps=step['stage3_total_sweeps'],outputs=outputs)
        if profile is None:
            s=read_f32(folder/'sigma.bin',(b,n))
            u=read_f32(folder/'Q.bin',x.shape)
            vt=read_f32(folder/'Vt.bin',x.shape)
            require((s>0).all() and (np.diff(s,axis=1)<=0).all(),'invalid singular values')
            acc,summary,rows=distribution(x,s,u,vt)
            require(rows['positive_nonunit']==0 and
                    max(acc[k] for k in ('u_orth_max','vt_orth_max','reconstruction_max'))<5e-5,
                    'invalid singular vectors')
            rec.update(accuracy=acc,summary=summary,rows=rows)
        else:
            require(rec['outputs']==profile['outputs'] and rec['sweeps']==profile['sweeps'],
                    'sequential replay diverged')
            print(name,'matched, exporting',flush=True)
            rec.update(**export(folder,a.out,name))
    return rec


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('checked','binary','generator','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--timeout',type=int,default=24000)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    r=json.loads(a.checked.read_bytes())
    require(r['scope']=='camodel_full_batch' and r['solver']=='grouped'
            and r['generator']==sha(a.generator) and r['grouped']>0
            and r['script']==sha(Path(__file__).with_name('check_full_batch.py')),
            'need a previously checked grouped case')
    c=r['source']
    n,b,seed,cond,i=(int(c[k]) for k in ('n','batch','seed','cond','case_id'))
    require(c['suite']=='batch' and n==int(c['m']) and n in (8,16,24,32)
            and c['dtype']=='float32' and b==256,'unsupported case')
    name=f'profile_{i}'
    target=a.out/(name+'.json')
    if target.exists():
        raise FileExistsError(target)
    spec=importlib.util.spec_from_file_location('gen_matrix_batch',a.generator)
    g=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    x=g.generate_batch(n,n,b,cond,seed=seed,verbose=False)[0]
    require(x.shape==(b,n,n) and x.dtype==np.float32,'wrong generator')
    first=replay(a,r,x,f'check_{i}',None)
    second=replay(a,r,x,name,first)
    second.update(scope='camodel_full_batch_profile',profiler='msprof op simulator --export',
                  case_id=i,solver='sequential',input_sha256=r['input_sha256'],binary=sha(a.binary),
                  checked_sha256=sha(a.checked),script=sha(Path(__file__)),unprofiled=first)
    target.write_text(json.dumps(second,indent=2,allow_nan=False)+'\n')
    print(name,len(second['actors']),'actors')


if __name__=='__main__':
    main()
