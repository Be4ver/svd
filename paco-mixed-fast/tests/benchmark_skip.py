#!/usr/bin/env python3
"""Test unchanged-pair elision with identical executables and compare every output byte."""
import argparse
import json
from pathlib import Path
import statistics
import subprocess
import tempfile
import numpy as np
from benchmark_fast import TOL, prepare, sha
from validate_mixed import preflight, verify

FILES = ('Q.bin','Q_order.bin','B_rot.bin','Vt.bin','sigma.bin')


def measure(args,d,case,n,mode,enabled,reference):
    tag = f'{case}-{mode}-' + ('on' if enabled else 'off')
    with tempfile.TemporaryDirectory(dir=args.out) as tmp:
        out=Path(tmp)
        cmd=[str(args.binary.resolve()),'1',str(n),str(n),'1','40','100',
             '--compute-u','--repeat','4','--precision',mode,'--tol',TOL,
             '--input-dir',str(d),'--output-dir',tmp]
        if mode=='mixed':
            cmd.extend(['--mp-skip-unchanged-pairs','on' if enabled else 'off'])
        else:
            cmd.extend(['--qr','auto','--preserve-small-vt'])
            if enabled:
                cmd.append('--skip-unchanged-pairs')
        with (args.out/(tag+'.log')).open('w') as log:
            print(cmd,file=log,flush=True)
            preflight(log)
            subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,timeout=480,check=True)
        j=json.loads((out/'metrics.json').read_text())
        times=j['stream_ms']
        if (j['skip_unchanged_pairs']!=enabled or not j['converged'] or len(times)!=4
            or any(not r['stage3_converged'] for r in j['runs'])):
            raise ValueError('invalid convergence or configuration for '+tag)
        digests={name:sha(out/name) for name in FILES}
        # One full FP64 verification for bitwise-identical pairs is sufficient.
        if reference and reference['factors']==digests:
            errors=reference['accuracy']
        else:
            a=np.fromfile(d/'A_batch.bin',np.float32).reshape(n,n)
            errors=verify(a,out,np.load(d/'sigma_ref.npy'))
            if mode=='mixed' and errors['max_relative_s']>=1e-5:
                raise ValueError('inaccurate spectrum for '+tag)
        warm=statistics.mean(times[1:])
        print(tag,j['runs'][-1]['stage3_sweeps'],round(warm,3),flush=True)
        return dict(enabled=enabled,cmd=cmd,metrics=j,warm_ms=warm,
                    factors=digests,accuracy=errors)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('binary','input-root','generated','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--cases',nargs='+',default=['kappa1e4_1024','kappa1e8_1024',
        'kappa1e4_4096','kappa1e8_4096','kappa1e4_8192','kappa1e8_8192'])
    args=p.parse_args()
    if not __debug__:
        p.error('validation requires assertions')
    args.out.mkdir(parents=True,exist_ok=False)
    result=dict(binary_sha256=sha(args.binary),driver_sha256=sha(Path(__file__)),
                validator_sha256=sha(Path(__file__).with_name('validate_mixed.py')),pairs=[])
    for i,case in enumerate(args.cases):
        d,info=prepare(args,case)
        for idx,mode in enumerate(('mixed','fp32')):
            first=bool((i+idx)%2)
            a=measure(args,d,case,info['n'],mode,first,None)
            b=measure(args,d,case,info['n'],mode,not first,a)
            on,off=(a,b) if first else (b,a)
            same=a['factors']==b['factors']
            speed=off['warm_ms']/on['warm_ms']
            result['pairs'].append(dict(**info,mode=mode,first=first,on=on,off=off,
                                        same_outputs=same,off_over_on=speed))
            print(case,mode,'off/on',round(speed,4),'equal',same,flush=True)
            (args.out/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    return int(any(not pair['same_outputs'] for pair in result['pairs']))


if __name__=='__main__':
    raise SystemExit(main())
