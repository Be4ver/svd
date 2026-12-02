#!/usr/bin/env python3
"""Alternate QR/direct complete calls; preserve warm samples and FP64 checks."""
import argparse
import json
from pathlib import Path
import subprocess
import numpy as np

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--exe',type=Path,required=True)
p.add_argument('--device',type=int,default=0)
p.add_argument('--artifacts',type=Path,default=Path('logs/rectangular-qr-benchmark'))
p.add_argument('--shapes',default='1024x128,128x1024,4096x128,128x4096')
args=p.parse_args()
args.artifacts.mkdir(parents=True,exist_ok=True)
rng=np.random.default_rng(20261126)
results=[]
for shape in args.shapes.split(','):
    m,n=map(int,shape.split('x'))
    a=rng.normal(size=(m,n)).astype(np.float32)
    root=args.artifacts/shape
    root.mkdir(exist_ok=True)
    a.tofile(root/'A_batch.bin')
    ref=np.linalg.svd(a.astype(float),compute_uv=False)
    for compute_u in (False,True):
        runs=[]
        for idx,mode in enumerate(('off','on','on','off')):
            out=root/f'u{int(compute_u)}_{idx}_{mode}'
            cmd=[str(args.exe.resolve()),str(args.device),str(m),str(n),'1','0','100',
                 '--block','32','--gram-partials','--repeat','3','--qr',mode,
                 '--input-dir',str(root.resolve()),'--output-dir',str(out.resolve())]
            if compute_u: cmd+=['--compute-u']
            run=subprocess.run(cmd,capture_output=True,text=True,timeout=600)
            out.mkdir(exist_ok=True)
            (out/'run.log').write_text(run.stdout+run.stderr)
            assert run.returncode==0 and '[ERROR]' not in run.stdout,run.stdout+run.stderr
            met=json.loads((out/'metrics.json').read_text())
            assert met['converged'],met
            s=np.fromfile(out/'sigma.bin',np.float32).astype(float)
            sigma_error=float(np.max(np.abs(s-ref))/ref[0])
            assert sigma_error<1e-4,sigma_error
            if compute_u:
                order=np.fromfile(out/'Q_order.bin',np.int32)
                q=np.memmap(out/'Q.bin',np.float32,mode='r',shape=(m,m))
                thin=q[order].astype(float).T
                v=np.fromfile(out/'Vt.bin',np.float32).reshape(min(m,n),n).astype(float)
                reconstruction=float(np.linalg.norm(a-(thin*s)@v)/np.linalg.norm(a))
                assert reconstruction<2e-3,reconstruction
            else: reconstruction=None
            runs.append(dict(mode=mode,metrics=met,sigma_error=sigma_error,reconstruction=reconstruction))
        summary=dict(shape=shape,compute_u=compute_u,runs=runs)
        for mode in ('off','on'):
            samples=[t for r in runs if r['mode']==mode for t in r['metrics']['stream_ms'][1:]]
            summary[mode]=dict(median_ms=float(np.median(samples)),min_ms=min(samples),max_ms=max(samples),samples=samples,
                               sweeps=[r['metrics']['sweeps'] for r in runs if r['mode']==mode])
        summary['speedup']=summary['off']['median_ms']/summary['on']['median_ms']
        results.append(summary)
        (args.artifacts/'results.json').write_text(json.dumps(results,indent=2))
        print(json.dumps({k:v for k,v in summary.items() if k!='runs'}),flush=True)
