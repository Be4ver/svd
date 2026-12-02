#!/usr/bin/env python3
"""Require R accumulation to preserve the original circle SVD path bit for bit."""
import argparse
import json
from pathlib import Path
import subprocess
import numpy as np
from run_compute_u import validate_q
from run_npu import validate


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exe',type=Path,required=True)
    parser.add_argument('--artifacts',type=Path,required=True)
    args=parser.parse_args()
    rng=np.random.default_rng(20261122)
    cases=[('four_one_core',3,64,83,16,2),('six_blocks',2,96,113,16,4),
           ('eight_two_cores',5,128,97,16,4),('ten_blocks',1,160,173,16,0),
           ('b32_all_cores',1,256,199,32,0),('b64_four',2,256,193,64,0),
           ('b64_eight',2,512,513,64,0),('tail',3,49,83,16,0),
           ('two_fallback',2,17,49,16,0),('zero',2,128,73,16,4),
           ('identity',2,256,256,64,0),
           ('fixed_1_l0c',3,96,113,16,4),
           ('fixed_2_l0c',3,96,113,16,4),
           ('fixed_3_l0c',3,96,113,16,4)]
    results=[]
    for name,batch,rows,cols,block,cores in cases:
        root=args.artifacts/name
        inp=root/'input'; inp.mkdir(parents=True,exist_ok=True)
        a=rng.normal(size=(batch,rows,cols)).astype(np.float32)
        partial=name.startswith('fixed_')
        fixed=name in ('zero','identity') or partial
        sweeps=int(name.split('_')[1]) if partial else 5 if fixed else 100
        if name=='zero': a[:]=0
        if name=='identity': a[:]=np.eye(rows,cols,dtype=np.float32)
        a.tofile(inp/'A_batch.bin')
        result={'case':name,'shape':list(a.shape),'block':block}
        for mode in ('direct','accum'):
            out=root/mode
            cmd=[str(args.exe.resolve()),'0',str(rows),str(cols),str(batch),str(cores),
                 str(sweeps),'--block',str(block),'--repeat','3',
                 '--gram-l0c' if name.endswith('_l0c') else '--gram-partials','--compute-u',
                 '--input-dir',str(inp.resolve()),'--output-dir',str(out.resolve())]
            if mode=='accum': cmd.append('--r-accumulate')
            if fixed: cmd.append('--fixed-sweeps')
            p=subprocess.run(cmd,capture_output=True,text=True,timeout=180)
            (root/(mode+'.log')).write_text(p.stdout+p.stderr)
            assert p.returncode==0,(name,mode,p.stdout,p.stderr[-10000:])
            metrics=json.loads((out/'metrics.json').read_text())
            if not partial: assert metrics['converged'],(name,mode,metrics)
            result[mode]={'sweeps':metrics['sweeps'],'converged':metrics['converged'],
                          'ms':metrics['stream_ms'],**validate_q(a,out,require_reconstruction=not partial)}
            if not partial: result[mode].update(validate(a,out))
        assert result['direct']['sweeps']==result['accum']['sweeps'],result
        assert result['direct']['converged']==result['accum']['converged'],result
        for filename in ('B_rot.bin','sigma.bin','Vt.bin','Q_order.bin'):
            assert (root/'direct'/filename).read_bytes()==(root/'accum'/filename).read_bytes(),(name,filename)
        qd=np.fromfile(root/'direct'/'Q.bin',np.float32)
        qa=np.fromfile(root/'accum'/'Q.bin',np.float32)
        result['q_difference_max']=float(np.max(np.abs(qd-qa)))
        results.append(result)
        print(json.dumps(result),flush=True)
        (args.artifacts/'summary.json').write_text(json.dumps(results,indent=2))
    # Negative modes are rejected before a launch, and before reading inputs.
    for flags in (['--r-accumulate'],['--compute-u','--r-accumulate','--grouped-pairs'],
                  ['--compute-u','--r-accumulate','--no-overlap'],
                  ['--compute-u','--r-accumulate','--pipeline-jobs','1']):
        p=subprocess.run([str(args.exe.resolve()),'0','64','64','1']+flags,capture_output=True,text=True)
        assert p.returncode!=0 and 'error:' in p.stderr,(flags,p.stdout,p.stderr)
    print('PASS unchanged circle B/S/Vt, Q accumulation, repeats, tails, inactive and CLI checks',flush=True)

if __name__=='__main__': main()
