#!/usr/bin/env python3
"""Test per-matrix scale and row-map isolation with four dissimilar inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import numpy as np
import scipy.linalg as la
from benchmark_vlow_pipeline import make_matrix
from validate_mixed import preflight


def exercise(binary, folder, mode, lanes, block):
    n, batch = 193, 4
    inputs = np.stack([make_matrix(n,n,kind,6351+i)*np.float32(scale) for i,(kind,scale)
                       in enumerate([('gaussian', 1.0), ('kappa1e4', 1e-9),
                                     ('dct_k100', 1e9), ('kappa1e4', 8.0)])])
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        p=Path(tmp)
        inputs.tofile(p/'A_batch.bin')
        cmd=[str(binary),'1',str(n),str(n),str(batch),str(lanes),'100','--block',str(block),
             '--precision',mode,'--qr','on','--compute-u','--repeat','3',
             '--input-dir',tmp,'--output-dir',tmp]
        with (folder/f'{mode}-{lanes}.log').open('w') as log:
            preflight(log)
            proc=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,timeout=240)
        if proc.returncode:
            raise RuntimeError('solver failed '+str(proc.returncode))
        j=json.loads((p/'metrics.json').read_text())
        assert j['converged'] and j['batch']==batch and len(j['runs'])==3
        assert j['fp16_block_scaled']==(mode=='fp16')
        assert all(x['stage3_converged'] for x in j['runs'])
        s=np.fromfile(p/'sigma.bin',np.float32).reshape(batch,n).astype(float)
        q=np.fromfile(p/'Q.bin',np.float32).reshape(batch,n,n).astype(float)
        vt=np.fromfile(p/'Vt.bin',np.float32).reshape(batch,n,n).astype(float)
        b=np.fromfile(p/'B_rot.bin',np.float32).reshape(batch,n,n).astype(float)
        index=np.fromfile(p/'Q_order.bin',np.int32).reshape(batch,n)
        values=[]
        for i,a in enumerate(inputs.astype(float)):
            assert np.array_equal(np.sort(index[i]),np.arange(n))
            assert np.all(np.diff(s[i])<=0) and np.all(s[i]>=0)
            u=q[i,index[i],:].T
            ref=la.svdvals(a)
            errors=dict(recon=la.norm((u*s[i])@vt[i]-a)/la.norm(a),
                        rel_s=la.norm(s[i]-ref)/la.norm(ref),
                        qa_b_rot=la.norm(q[i]@a-b[i])/la.norm(a),
                        orth_u=la.norm(u.T@u-np.eye(n))/np.sqrt(n),
                        orth_v=la.norm(vt[i]@vt[i].T-np.eye(n))/np.sqrt(n))
            assert all(x<(0.04 if mode=='fp16' else 1e-5) for x in errors.values()), errors
            values.append(errors)
    return dict(precision=mode,aiv=lanes,block=block,n=n,batch=batch,repeat=3,errors=values)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--binary',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    if not __debug__:
        p.error('run validation with assertions enabled')
    args.out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for precision in ('fp16','fp32'):
        for lanes,block in ((6,16),(40,32)):
            row=exercise(args.binary.resolve(),args.out,precision,lanes,block)
            rows.append(row)
            print(precision,lanes,'passed',flush=True)
    manifest=dict(binary_sha256=hashlib.sha256(args.binary.read_bytes()).hexdigest(),runs=rows)
    (args.out/'batch_checks.json').write_text(json.dumps(manifest,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
