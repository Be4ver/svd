#!/usr/bin/env python3
"""Check the narrow two-matrix ending of cyclic AIV batches on CAModel."""
import argparse
import csv
import importlib.util
import json
from pathlib import Path
import tempfile

import numpy as np

from benchmark_balance import sha
from benchmark_micro_batch import require,read_f32
from benchmark_aspect import OUTPUTS
from check_camodel import simulate
from check_full_batch import distribution


def plan(n,b):
    width=8 if n==8 else 4
    counts=[len(range(i,b,40)) for i in range(40)]
    tails=[c%width for c in counts]
    single=tails.count(1)
    pairs=tails.count(2)
    capacity=width if max(counts)>2 else 2 if pairs else 1
    return dict(pairs=pairs,single=single,grouped=b-single,capacity=capacity)


def run(a,r,x,mode):
    b,n,_=x.shape
    i=int(r['case_id'])
    want_u,want_v=OUTPUTS[mode]
    name=f'pair_{i}_{mode}'
    dest=a.out/(name+'.json')
    if dest.exists():
        raise FileExistsError(dest)
    cmd=['graph',n,n,b,40,100,'--precision','mixed','--preset','aspect']
    if want_u:
        cmd+=['--compute-u']
    cmd+=['--compute-vt','on' if want_v else 'off','--no-b-rot',
          '--input-dir','.','--output-dir','.']
    cfg=plan(n,b)
    with tempfile.TemporaryDirectory(prefix='micro-two-') as t:
        d=Path(t)
        src=d/'A_batch.bin'
        x.tofile(src)
        require(sha(src)==a.expected,'wrong original input')
        result=simulate(a,d,a.out,name,cmd)
        m=json.loads((d/'metrics.json').read_bytes())
        step,=m['runs']
        require(m['aiv']==40 and m['aic']==0 and m['batch']==b and m['converged']
                and m['scale_per_matrix'] and m['matrix_schedule']=='cyclic'
                and m['grouped_matrices']==cfg['grouped'] and m['group_capacity']==cfg['capacity']
                and m['accurate_tail'] and step['converged_matrices']==b
                and not m['qr_row_norm_order'] and sha(src)==a.expected,'dispatch')
        s=read_f32(d/'sigma.bin',(b,n))
        require((s>0).all() and (np.diff(s,axis=1)<=0).all(),'invalid spectrum')
        expected={'sigma.bin'}
        if want_u:
            expected.add('Q.bin')
            u=read_f32(d/'Q.bin',x.shape)
        if want_v:
            expected.add('Vt.bin')
            vt=read_f32(d/'Vt.bin',x.shape)
        if want_u or want_v:
            expected.add('Q_order.bin')
            order=np.fromfile(d/'Q_order.bin',np.int32).reshape(b,n)
            require((order==np.arange(n)).all(),'wrong order')
        hashes={p.name:sha(p) for p in d.glob('*.bin') if p!=src}
        require(set(hashes)==expected,'wrong output set')
        if want_u and want_v:
            acc,summary,rows=distribution(x,s,u,vt)
            require(max(acc[k] for k in ('u_orth_max','vt_orth_max','reconstruction_max'))<5e-5
                    and rows['positive_nonunit']==0,'invalid factors')
            result.update(accuracy=acc,summary=summary,rows=rows)
        result.update(scope='camodel_two_suffix',source=r,input_sha256=a.expected,
                      script=sha(Path(__file__)),generator=sha(a.generator),binary=sha(a.binary),
                      flags=cfg,sweeps=step['stage3_total_sweeps'],mode=mode,outputs=hashes)
    dest.write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')
    print(i,mode,cfg,result['model_ticks'],flush=True)
    return hashes


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('binary','generator','csv','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--case-id',type=int,required=True)
    p.add_argument('--expected',required=True)
    p.add_argument('--modes',nargs='+',choices=OUTPUTS,default=['withU','noU'])
    p.add_argument('--timeout',type=int,default=34000)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    with a.csv.open(encoding='utf-8-sig',newline='') as f:
        r,=[s for s in csv.DictReader(f) if int(s['case_id'])==a.case_id]
    n,b,seed,cond=(int(r[k]) for k in ('n','batch','seed','cond'))
    require(n in (8,16,24,32) and int(r['m'])==n and 40<=b<=2048
            and r['dtype']=='float32' and r['suite']=='batch','unexpected case')
    spec=importlib.util.spec_from_file_location('gen_matrix_batch',a.generator)
    g=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    x=g.generate_batch(n,n,b,cond,seed=seed,verbose=False)[0]
    require(x.dtype==np.float32 and x.shape==(b,n,n),'wrong input')
    outputs={}
    for mode in a.modes:
        for k,h in run(a,r,x,mode).items():
            require(outputs.setdefault(k,h)==h,'inconsistent output switch')


if __name__=='__main__':
    main()
