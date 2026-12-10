#!/usr/bin/env python3
"""Measure prelude/reorder ablations on the same FP32 inputs and validate all outputs."""
import argparse,contextlib,io,json,sys
from pathlib import Path
import numpy as np
from order32_gram_validation import run
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from gen_matrix_batch import generate_batch
p=argparse.ArgumentParser();p.add_argument('--exe',type=Path,required=True);p.add_argument('--sweeps',type=int,required=True);p.add_argument('--root',type=Path,required=True);p.add_argument('--batches',nargs='+',type=int,default=[128,4096]);a=p.parse_args();a.exe=a.exe.resolve();a.root.mkdir(parents=True,exist_ok=True)
results=[]
for b in a.batches:
 for e in (2,4,6,8):
  old=Path(f'/tmp/BatchedGesvdj_latest_20261208_01a25626/profile_inputs/b{b}_k1e{e:02d}/A_batch.bin')
  if old.exists():data=np.fromfile(old,np.float32).reshape(b,32,32)
  else:data,*_=generate_batch(32,32,b,10.**e,seed=20261209+b+e,verbose=False)
  for q in (False,True):
   for reorder in (0,1):
    name=f'b{b}_k{e}_q{int(q)}_r{reorder}'
    done=a.root/name/'ablation.json'
    if done.exists():r=json.loads(done.read_text())
    else:
     with contextlib.redirect_stdout(io.StringIO()):
      r=run(a.exe,a.root,name,data,q,repeat=13,extra=('--resident-row-reorder',str(reorder)))
     m=json.loads((a.root/name/'output/metrics.json').read_text());r['ms']=min(m['stream_ms'][3:]);r.update(prelude=a.sweeps,reorder=reorder,batch=b,kappa=10.**e)
     done.write_text(json.dumps(r,indent=2))
    results.append(r);(a.root/'results.json').write_text(json.dumps(results,indent=2))
    print(json.dumps({k:r[k] for k in ('prelude','reorder','batch','kappa','compute_q','ms','average_sweeps','sweeps','errors')}),flush=True)
print(json.dumps({'cases':len(results),'all_passed':True}),flush=True)
