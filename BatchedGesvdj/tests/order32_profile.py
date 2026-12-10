#!/usr/bin/env python3
import argparse,csv,json,subprocess,hashlib,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from benchmark_comparison import validate
p=argparse.ArgumentParser();p.add_argument('--exe',type=Path,required=True);p.add_argument('--root',type=Path,required=True);p.add_argument('--extra',nargs='*',default=[]);args=p.parse_args()
source=Path('/tmp/BatchedGesvdj_latest_20261208_01a25626/profile_inputs')
args.root.mkdir(parents=True,exist_ok=True)
rows=[]
for b in (32,64,128,256,1024,4096):
 for k in ('1e02','1e08'):
  inp=source/f'b{b}_k{k}'
  data=np.fromfile(inp/'A_batch.bin',np.float32).reshape(b,32,32)
  for q in (False,True):
   mode='withU' if q else 'noU'; name=f'b{b}_k{k}_{mode}';out=args.root/'runs'/name
   cmd=[str(args.exe.resolve()),'32','32',str(b),'--device','0','--repeat','13','--input-dir',str(inp),'--output-dir',str(out),*args.extra]
   if q:cmd+=['--compute-q']
   run=subprocess.run(cmd,capture_output=True,text=True,timeout=600)
   (args.root/f'{name}.log').write_text(run.stdout+run.stderr)
   if run.returncode:raise RuntimeError(name+run.stdout+run.stderr)
   m=json.loads((out/'metrics.json').read_text());assert m['converged'],name
   errors=validate(data,out,q)
   r=dict(batch=b,kappa=k,mode=mode,stream_ms=min(m['stream_ms'][3:]),sweeps=m['sweeps'],average_sweeps=m['average_sweeps'],aiv_prelude_sweeps=m['l2_plan']['aiv_prelude_sweeps'],max_error=max(errors.values()),sigma_error=errors['sigma'])
   for phase,stats in m['phase_cycles'].items():
    for stat in ('median','max'):r[phase+'_'+stat]=stats[stat]
   rows.append(r);print(json.dumps(r),flush=True)
   with (args.root/'summary.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(r));w.writeheader();w.writerows(rows)
print(json.dumps({'cases':len(rows),'binary_sha256':hashlib.sha256(args.exe.read_bytes()).hexdigest()}),flush=True)
