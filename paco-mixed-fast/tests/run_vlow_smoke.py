#!/usr/bin/env python3
"""Device regression for V_low tails, no-U, safe scaling and failed-run JSON."""
import argparse
import json
from pathlib import Path
import subprocess
import numpy as np
import scipy.linalg as la
from validate_mixed import preflight, verify


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--binary',type=Path,default=Path('build-vlow/jacobi_svd_main'))
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    records=[]
    cases=[(129,63,1.0,True,100),(129,129,1.0,True,100),
           (1024,768,1.0,True,100),(65,31,1e-30,True,100),
           (65,31,1e30,True,100),(129,63,1.0,False,100),
           (129,129,1.0,True,1)]
    for m,n,scale,want_u,sweeps in cases:
        for precision in ('fp16','fp32'):
            label=f'{m}x{n}_scale{scale:g}_u{int(want_u)}_sw{sweeps}_{precision}'
            directory=args.output/label
            directory.mkdir(parents=True,exist_ok=True)
            a=(np.random.default_rng(m+n).standard_normal((m,n))*scale).astype(np.float32)
            a.tofile(directory/'A_batch.bin')
            reference=la.svdvals(a.astype(np.float64),check_finite=False)
            command=[str(args.binary.resolve()),'1',str(m),str(n),'1','40',str(sweeps),
                     '--precision','mixed-toms25','--mp-qr1-precision',precision,
                     '--input-dir',str(directory.resolve()),'--output-dir',str(directory.resolve())]
            if want_u:command.append('--compute-u')
            with (directory/'run.log').open('w') as log:
                log.write(repr(command)+'\n');log.flush();preflight(log)
                proc=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=180)
            metrics=json.loads((directory/'metrics.json').read_text())
            accuracy=verify(a,directory,reference,limit=None)
            if sweeps==1:
                assert proc.returncode!=0 and metrics['converged'] is False,metrics
                assert metrics['runs'][-1]['stage3_sweeps']==1,metrics
            else:
                assert proc.returncode==0 and metrics['converged'] is True,metrics
                keys=('rel_s','orth_v','recon','orth_u') if want_u else ('rel_s','orth_v')
                assert all(accuracy[k]<1e-5 for k in keys),accuracy
                if not want_u:assert not (directory/'Q.bin').exists()
            record=dict(case=label,status='passed',accuracy=accuracy,runs=metrics['runs'])
            records.append(record)
            (args.output/'results.json').write_text(json.dumps(records,indent=2))
            print(label,'passed',accuracy,flush=True)


if __name__=='__main__':
    main()
