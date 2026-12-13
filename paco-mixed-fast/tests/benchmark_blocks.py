#!/usr/bin/env python3
"""Measure an explicit FP16 block size using the main comparison's accuracy checks."""
import argparse
import json
from pathlib import Path
import subprocess
from benchmark_fast import finish, prepare, sha
from validate_mixed import preflight


def run(args, case, fixed):
    d, info = prepare(args,case)
    mode='fp16_fixed' if fixed else 'fp16'
    directory = args.out/case/mode
    directory.mkdir(parents=True,exist_ok=False)
    n=str(info['n'])
    cmd=[str(args.binary.resolve()),'1',n,n,'1','40','8' if fixed else '100',
         '--compute-u','--repeat',str(args.repeat),'--input-dir',str(d),
         '--output-dir',str(directory),'--precision','fp16','--block',str(args.block)]
    if fixed:
        cmd.append('--fixed-sweeps')
    else:
        cmd.extend(['--qr','auto','--fp16-tol','0.001'])
    with (directory/'run.log').open('w') as log:
        print(cmd,file=log,flush=True)
        preflight(log)
        proc=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,timeout=900)
    if proc.returncode not in (0,2):
        raise RuntimeError('inspect '+str(directory/'run.log'))
    row=dict(info,mode=mode,cmd=cmd,binary_sha256=sha(args.binary),
             driver_sha256=sha(Path(__file__)),returncode=proc.returncode,
             validator_sha256=sha(Path(__file__).with_name('validate_mixed.py')))
    finish(args,mode,directory,d,row)
    metrics=json.loads((directory/'metrics.json').read_text())
    assert metrics['fp16_block_scaled'] and metrics['block']==args.block
    return row


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ('binary','input-root','generated','out'):
        parser.add_argument('--'+k,type=Path,required=True)
    parser.add_argument('--block',type=int,choices=[16,32,64],default=32)
    parser.add_argument('--cases',nargs='+',default=['kappa1e4_8192','kappa1e8_8192'])
    args=parser.parse_args()
    if not __debug__:
        parser.error('validation needs assertions')
    args.repeat=4
    args.keep_factors=False
    args.out=args.out.resolve()
    args.out.mkdir(parents=True,exist_ok=False)
    values=[]
    for case in args.cases:
        for fixed in [True,False]:
            values.append(run(args,case,fixed))
            (args.out/'results.json').write_text(json.dumps(values,indent=2,allow_nan=False))
