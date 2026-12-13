#!/usr/bin/env python3
"""Compare one full CLI invocation including ACL startup, transfers and file I/O."""
import argparse
import json
from pathlib import Path
import statistics
import subprocess
import tempfile
import time
import numpy as np
from benchmark_fast import FLAGS, TOL, prepare, sha
from validate_mixed import preflight


def measure(args, data, info, mode, index):
    n = str(info['n'])
    exe, flags = FLAGS[mode]
    binary = getattr(args, exe).resolve()
    with tempfile.TemporaryDirectory(dir=args.out) as folder:
        d = Path(folder)
        cmd = [str(binary),'1',n,n,'1','40','100','--compute-u','--repeat','1',
               '--input-dir',str(data),'--output-dir',folder,*flags.split(),'--tol',TOL]
        # Exclude the status checks and the verification from CLI time.
        with (args.out/f"{info['case']}-{index}-{mode}.log").open('w') as log:
            preflight(log)
            start = time.perf_counter_ns()
            proc = subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,timeout=300)
            ms = (time.perf_counter_ns()-start)/1e6
        proc.check_returncode()
        timing = json.loads((d/'metrics.json').read_text())
        ref = np.load(data/'sigma_ref.npy')
        s = np.fromfile(d/'sigma.bin',np.float32).astype(float)
        if not timing['converged'] or len(timing['stream_ms'])!=1 or s.shape!=ref.shape:
            raise ValueError('invalid output')
        if not all((d/f).stat().st_size==4*int(n)**2 for f in ('Q.bin','Vt.bin','B_rot.bin')):
            raise ValueError('incomplete output')
        rel = float(np.linalg.norm(s-ref)/np.linalg.norm(ref))
        peak = float(np.max(np.abs(s/ref-1)))
        if not rel<1e-5 or (mode=='mixed' and not peak<1e-5):
            raise ValueError('singular value error')
        return dict(**info,mode=mode,index=index,cmd=cmd,binary_sha256=sha(binary),
                    process_ms=ms,stream_ms=timing['stream_ms'][0],rel_s=rel,max_relative_s=peak)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('binary','base','input-root','generated','out'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--cases',nargs='+',default=['kappa1e8_1024','kappa1e8_4096','kappa1e8_8192'])
    p.add_argument('--rounds',type=int,default=2)
    args=p.parse_args()
    if not 1<=args.rounds<=10:
        p.error('rounds must be 1..10')
    args.out.mkdir(parents=True,exist_ok=True)
    records=[]
    for case in args.cases:
        data, info=prepare(args,case)
        for index in range(2*args.rounds):
            modes=['original','mixed'] if index%2==0 else ['mixed','original']
            for mode in modes:
                row=measure(args,data,info,mode,index)
                records.append(row)
                (args.out/'process.json').write_text(json.dumps(records,indent=2,allow_nan=False))
                print(case,index,mode,round(row['process_ms'],1),flush=True)
        times=[statistics.median(r['process_ms'] for r in records
               if r['case']==case and r['mode']==m) for m in ('original','mixed')]
        print(case,'median process ms',*times,'ratio',times[0]/times[1],flush=True)


if __name__=='__main__':
    main()
