#!/usr/bin/env python3
"""Measure logical Jacobi workers inside the fixed 20-AIC rectangular launch."""
import argparse
import json
from pathlib import Path
import statistics
import subprocess

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--exe',type=Path,required=True)
p.add_argument('--input-dir',type=Path,required=True)
p.add_argument('--artifacts',type=Path,required=True)
args=p.parse_args()
results=[]
for cores in (8,4,2,16,40,4,8):
    out=(args.artifacts/f'run{len(results)}_aiv{cores}').resolve()
    out.mkdir(parents=True,exist_ok=True)
    cmd=[str(args.exe.resolve()),'0','4096','128','1',str(cores),'100',
         '--qr','on','--block','16','--gram-partials','--repeat','40',
         '--input-dir',str(args.input_dir.resolve()),'--output-dir',str(out)]
    run=subprocess.run(cmd,capture_output=True,text=True,timeout=240)
    (out/'run.log').write_text(run.stdout+run.stderr)
    assert run.returncode==0,run.stdout+run.stderr
    d=json.loads((out/'metrics.json').read_text())
    assert d['converged'] and d['kernel_launches_per_run']==1,d
    result=dict(aiv=cores,**{k:statistics.median(d[k][5:]) for k in
        ('stream_ms','qr_prepare_ms','qr_core_ms','jacobi_ms','recovery_ms')})
    results.append(result)
    (args.artifacts/'results.json').write_text(json.dumps(results,indent=2))
    print(json.dumps(result),flush=True)
