#!/usr/bin/env python3
"""Replay verified with-U outputs on a clean build and profile both AIV schedules."""
import argparse
import importlib.util
import json
from pathlib import Path
import tempfile

import numpy as np

from benchmark_balance import sha
from benchmark_micro_batch import require
from check_camodel import simulate
from check_two_suffix import plan
from profile_full_batch import export


def verify_case(checked, generator):
    r=json.loads(checked.read_bytes())
    suffix=r['scope']=='camodel_two_suffix'
    if suffix:
        require(r['mode']=='withU','withU only')
        src='check_two_suffix.py'
    else:
        require(r['scope']=='camodel_full_batch' and r['solver']=='grouped','unexpected reference')
        src='check_full_batch.py'
    require(r['generator']==sha(generator) and r['script']==sha(Path(__file__).with_name(src))
            and r['errors']==r['ldp_diagnostics']==0,'unverified original')
    c=r['source']
    n,b,i=map(int,(c['n'],c['batch'],c['case_id']))
    require(n in (8,16,24,32) and b in (64,256) and c['suite']=='batch'
            and c['dtype']=='float32' and int(c['m'])==n,'wrong case')
    cfg=plan(n,b)
    grouped=cfg['grouped'] if suffix else cfg['grouped']-2*cfg['pairs']
    require(cfg['pairs'] and (r['flags']==cfg if suffix else r['grouped']==grouped),'wrong groups')
    cap=cfg['capacity'] if grouped else 1
    cmd=['graph',n,n,b,40,100,'--precision','mixed','--preset','aspect',
         '--compute-u','--compute-vt','on','--no-b-rot','--input-dir','.','--output-dir','.']
    require(r['params']==cmd and set(r['outputs'])=={'sigma.bin','Q.bin','Q_order.bin','Vt.bin'},
            'incompatible parameters')
    return r,n,b,i,suffix,grouped,cap


def run(a):
    r,n,b,i,suffix,grouped,cap=verify_case(a.checked,a.generator)
    c=r['source']
    name=f'suffix_profile_{i}'
    dest=a.out/(name+'.json')
    if dest.exists():
        raise FileExistsError(dest)
    # The host and other kernels can change across builds. Require identity
    # of the entire AIV object and all output bytes for this particular run.
    require(sha(a.checked_binary)==r['binary'] and sha(a.checked_object)==sha(a.aiv_object),
            'different reference binary or AIV object')
    spec=importlib.util.spec_from_file_location('gen_matrix_batch',a.generator)
    g=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    x=g.generate_batch(n,n,b,int(c['cond']),seed=int(c['seed']),verbose=False)[0]
    require(x.dtype==np.float32 and x.shape==(b,n,n),'matrix type or shape')
    with tempfile.TemporaryDirectory(prefix='svd-op-pair-') as tmp:
        d=Path(tmp)
        original=d/'A_batch.bin'
        x.tofile(original)
        require(sha(original)==r['input_sha256'],'input mismatch')
        rec=simulate(a,d,a.out,name,r['params'])
        out={p.name:sha(p) for p in d.glob('*.bin') if p!=original}
        m=json.loads((d/'metrics.json').read_bytes())
        step,=m['runs']
        require(sha(original)==r['input_sha256'] and out==r['outputs'] and m['converged']
                and step['converged_matrices']==b and step['stage3_total_sweeps']==r['sweeps']
                and m['aiv']==40 and m['aic']==0 and m['batch']==b and m['matrix_schedule']=='cyclic'
                and m['scale_per_matrix'] and m['accurate_tail'] and not m['qr_row_norm_order']
                and m['grouped_matrices']==grouped and m['group_capacity']==cap
                and rec['errors']==0 and len(rec['model_ticks'])==1,'replayed graph diverged')
        print(name,'verified',b,'outputs, exporting',flush=True)
        report=export(d,a.out,name)
        require(len(report['actors'])==40,'unexpected AIC participants')
        rec.update(scope='camodel_suffix_profile',profiler='msprof op simulator --export',
                   case_id=i,suffix=suffix,grouped=grouped,capacity=cap,checked_sha256=sha(a.checked),
                   checked_binary=r['binary'],binary=sha(a.binary),aiv_object=sha(a.aiv_object),
                   script=sha(Path(__file__)),exporter=sha(Path(__file__).with_name('profile_full_batch.py')),
                   outputs=out,sweeps=r['sweeps'],input_sha256=r['input_sha256'],**report)
        dest.write_text(json.dumps(rec,allow_nan=False,indent=2)+'\n')
        print(name,len(report['actors']),'AIV',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('binary','aiv-object','generator','checked','checked-binary','checked-object','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--timeout',type=int,default=24000)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    run(a)


if __name__=='__main__':
    main()
