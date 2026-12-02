#!/usr/bin/env python3
"""Verify QR routing, accumulator parity, tunings and unchanged direct outputs."""
import argparse
import json
from pathlib import Path
import subprocess
import numpy as np
from run_rectangular_qr import check


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--exe',type=Path,required=True)
    p.add_argument('--baseline',type=Path,required=True)
    p.add_argument('--device',type=int,default=0)
    p.add_argument('--artifacts',type=Path,default=Path('artifacts/qr-routing'))
    args=p.parse_args()
    rng=np.random.default_rng(20261126)
    results=[]

    def run(name,a,flags,want_qr=True,u=True,block=32,cores=0,baseline=False):
        root=args.artifacts/name
        root.mkdir(parents=True,exist_ok=True)
        a.tofile(root/'A_batch.bin')
        out=root/'out'
        cmd=[str((args.baseline if baseline else args.exe).resolve()),str(args.device),
             str(a.shape[1]),str(a.shape[2]),str(len(a)),str(cores),'100',
             '--block',str(block),'--repeat','2','--gram-partials',
             '--input-dir',str(root.resolve()),'--output-dir',str(out.resolve()),*flags]
        if u: cmd+=['--compute-u']
        proc=subprocess.run(cmd,capture_output=True,text=True,timeout=240)
        (root/'run.log').write_text(proc.stdout+proc.stderr)
        assert proc.returncode==0 and '[ERROR]' not in proc.stdout and 'RegisterAscendBinary' not in proc.stdout,proc.stdout+proc.stderr
        if not baseline:
            result={'case':name,**check(a,out,u,want_qr)}
            results.append(result)
            print(json.dumps(result),flush=True)
            (args.artifacts/'results.json').write_text(json.dumps(results,indent=2))
        return out

    for m,n in ((193,67),(67,193)):
        a=rng.normal(size=(2,m,n)).astype(np.float32)
        for block,cores,flags in ((16,2,[]),(32,4,['--no-overlap']),
                                  (64,40,['--pipeline-jobs','1']),
                                  (32,4,['--r-accumulate'])):
            run(f'{m}x{n}_b{block}_c{cores}_{flags[0][2:] if flags else "default"}',a,['--qr','on',*flags],block=block,cores=cores)
    for m,n,flags,expected in ((65,65,['--qr','on'],True),
                                (129,33,[],True),(33,129,[],True),
                                (129,33,['--qr-ratio','5'],False),
                                (65,33,[],False)):
        run(f'route_{m}x{n}_{expected}',rng.normal(size=(2,m,n)).astype(np.float32),flags,want_qr=expected)
    a=rng.normal(size=(31,193,17)).astype(np.float32)
    run('three_windows',a,['--qr','on'],u=False,cores=2)
    for m,n in ((33,257),(257,33),(65,65)):
        a=rng.normal(size=(2,m,n)).astype(np.float32)
        current=run(f'direct_{m}x{n}',a,['--qr','off'],want_qr=False)
        old=run(f'baseline_{m}x{n}',a,['--qr','off'],baseline=True)
        for file in ('B_rot.bin','sigma.bin','Vt.bin','Q.bin','Q_order.bin'):
            assert (current/file).read_bytes()==(old/file).read_bytes(),(m,n,file)
    for m,n in ((193,33),(33,193)):
        a=rng.normal(size=(3,m,n)).astype(np.float32)
        a[0]=np.eye(m,n,dtype=np.float32)*3
        left,_=np.linalg.qr(rng.normal(size=(m,33)))
        right,_=np.linalg.qr(rng.normal(size=(n,33)))
        a[1]=(left*np.geomspace(1,1e-3,33))@right.T
        if m>=n: a[2,:,17:]=a[2,:,:1]
        else: a[2,17:]=a[2,:1]
        run(f'spectrum_{m}x{n}',a,['--qr','on'])
    for m,n in ((257,33),(33,257)):
        a=rng.normal(size=(6,m,n)).astype(np.float32)
        a*=np.array([0,1e-38,1e-20,1,1e20,1e30],np.float32)[:,None,None]
        run(f'scale_zero_{m}x{n}',a,['--qr','on'])
    run('wide_three_windows',rng.normal(size=(31,17,193)).astype(np.float32),['--qr','on'],u=False)
    for m,n in ((4096,17),(17,4096)):
        run(f'chunk_{m}x{n}',rng.normal(size=(15,m,n)).astype(np.float32),['--qr','on'],u=False)
    print(f'{len(results)} routing/numerical cases and 3 byte-identical baselines passed')


if __name__=='__main__':
    main()
