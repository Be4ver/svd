#!/usr/bin/env python3
"""Paired FP32 and mixed measurements on tall and non-power-of-two matrices."""
import argparse
import csv
import json
from pathlib import Path
import statistics
import subprocess
import tempfile
import numpy as np
from benchmark_fast import FLAGS, GATES, TOL, sha, recognized_exit
from benchmark_vlow_pipeline import save_input
from validate_mixed import preflight, verify

CASES = [('kappa1e8',1024,768),('kappa1e8',1537,769),('kappa1e4',2048,1024),
         ('kappa1e8',2048,1024),('kappa1e8',4096,2048),('kappa1e8',1536,1536),
         ('kappa1e8',3072,3072)]


def run(args, kind, m, n, mode, data, a, ref):
    key, flags=FLAGS[mode]
    binary=getattr(args,key).resolve()
    if mode=='original':
        flags=flags.replace('--qr auto','--qr on')
    label=f'{kind}_{m}x{n}'
    with tempfile.TemporaryDirectory(dir=args.out) as temp:
        f=Path(temp)
        cmd=[str(binary),'1',str(m),str(n),'1','40','100','--compute-u','--repeat','4',
             '--input-dir',str(data),'--output-dir',str(f),*flags.split(),'--tol',TOL]
        with (f/'run.log').open('w') as log:
            preflight(log)
            proc=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,timeout=500)
        if not (f/'metrics.json').exists() or not recognized_exit(mode,proc.returncode,f):
            raise RuntimeError(label+' '+mode+': '+(f/'run.log').read_text()[-350:])
        j=json.loads((f/'metrics.json').read_text())
        e=verify(a,f,ref,limit=None)
        s=np.fromfile(f/'sigma.bin',np.float32)
        assert s.shape==(n,) and np.all(np.diff(s)<=0) and (s>=0).all()
        if mode=='mixed':
            assert j['accurate_tail'] and j['refresh_side']==('right' if m>n else 'left')
        times=j['stream_ms']
        passed=(proc.returncode==0 and len(times)==4 and j['converged']
                and all(r['stage3_converged'] for r in j.get('runs',[]))
                and max(e[k] for k in (*GATES,'qa_b_rot'))<1e-5
                and (mode!='mixed' or e['max_relative_s']<1e-5))
        r=j.get('runs',[{}])[-1]
        e['sigma_min_relative']=float(abs(s[-1]-ref[-1])/ref[-1])
        return dict(case=label,m=m,n=n,kappa=float(ref[0]/ref[-1]),mode=mode,
                    binary_sha256=sha(binary),input_sha256=sha(data/'A_batch.bin'),
                    ref_sha256=sha(data/'sigma_ref.npy'),cmd=cmd,returncode=proc.returncode,
                    converged=j['converged'],passed=bool(passed),metrics=j,
                    sweeps=r.get('stage3_sweeps',j.get('sweeps')),
                    warm_ms=statistics.mean(times[1:]) if len(times)==4 else None,**e)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('binary','base','out','generated'):
        p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args()
    if not __debug__:
        p.error('do not disable validation assertions')
    args.out.mkdir(exist_ok=False,parents=True)
    records=[]
    for kind,m,n in CASES:
        data=args.generated/f'{kind}_{m}x{n}'/'input'
        a,ref=save_input(data,m,n,kind,0x51a7+m+n)
        for mode in ('original','vlow','mixed'):
            row=run(args,kind,m,n,mode,data,a,ref)
            records.append(row)
            print(row['case'],mode,row['passed'],row['sweeps'],row['warm_ms'],
                  'max relative %.3g'%row['max_relative_s'],flush=True)
            (args.out/'raw.json').write_text(json.dumps(records,indent=2,allow_nan=False))
    with (args.out/'summary.csv').open('w',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=['case','m','n','kappa','mode','converged','passed',
            'sweeps','warm_ms',*GATES,'qa_b_rot','max_relative_s','sigma_min_relative'],
            extrasaction='ignore')
        writer.writeheader()
        writer.writerows(records)
    return int(not all(r['passed'] for r in records if r['mode']=='mixed'))


if __name__=='__main__':
    raise SystemExit(main())
