#!/usr/bin/env python3
"""Verify one MIX_AIC task per SVD, including rectangular Q recovery."""
import argparse
import csv
import json
from pathlib import Path
import shlex
import subprocess

import numpy as np

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--exe', type=Path, required=True)
p.add_argument('--artifacts', type=Path, required=True)
p.add_argument('--device', type=int, default=0)
p.add_argument('--large', action='store_true', help='profile the 8192 shape boundary')
args = p.parse_args()
rng = np.random.default_rng(20261127)
results = []
cases = [('tall',4096,128,True,False), ('tall_q',257,33,True,True),
         ('wide',33,257,True,False), ('direct',128,128,False,False)]
if args.large:
    cases = [('tall_q',8192,128,True,True), ('wide',128,8192,True,False),
             ('direct_q',8192,8192,False,True)]
for name, m, n, qr, u in cases:
    root = (args.artifacts/name).resolve()
    root.mkdir(parents=True, exist_ok=True)
    rng.normal(size=(1,m,n)).astype(np.float32).tofile(root/'A_batch.bin')
    app = [str(args.exe.resolve()),str(args.device),str(m),str(n),'1','0','100',
           '--qr','on' if qr else 'off','--block','64' if min(m,n)>4096 else '16','--gram-partials',
           '--repeat','3','--input-dir',str(root),'--output-dir',str(root/'out')]
    if u:
        app.append('--compute-u')
    cmd = ['msprof','--output='+str(root/'profile'),'--task-time=on',
           '--runtime-api=on','--ai-core=off','--application='+shlex.join(app)]
    (root/'command.json').write_text(json.dumps(cmd,indent=2))
    run = subprocess.run(cmd,capture_output=True,text=True,timeout=240)
    (root/'profile.log').write_text(run.stdout+run.stderr)
    assert run.returncode == 0,run.stdout+run.stderr
    files = list((root/'profile').glob('PROF_*/mindstudio_profiler_output/op_summary_*.csv'))
    assert len(files) == 1,files
    tasks = list(csv.DictReader(files[0].open()))
    assert len(tasks) == 3,tasks
    assert all(t['Op Name']=='blocked_jacobi_fused' and t['Task Type']=='MIX_AIC' for t in tasks),tasks
    metrics = json.loads((root/'out/metrics.json').read_text())
    assert metrics['kernel_launches_per_run'] == 1,metrics
    assert metrics['converged'],metrics
    if qr:
        assert metrics['launch_aic']==20 and metrics['launch_aiv']==40,metrics
        assert all(abs(x-50000)<500 for x in metrics['device_counter_ticks_per_ms']),metrics
    result = dict(case=name,tasks=tasks,metrics=metrics)
    results.append(result)
    (args.artifacts/'results.json').write_text(json.dumps(results,indent=2))
    print(json.dumps(dict(case=name,launches=len(tasks),task_types=[t['Task Type'] for t in tasks])),flush=True)
