#!/usr/bin/env python3
"""Exercise original/refined native circle on a captured near-threshold pivot."""
import argparse
import json
from pathlib import Path
import subprocess
import numpy as np
from verify_shape_support import sha256


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--original',type=Path,required=True)
    p.add_argument('--refined',type=Path,required=True)
    p.add_argument('--panel',type=Path,required=True)
    p.add_argument('--artifacts',type=Path,required=True)
    p.add_argument('--columns',type=int,default=8192)
    p.add_argument('--block',type=int,choices=[16,32,64],default=64)
    p.add_argument('--correlation',type=float)
    p.add_argument('--device',type=int,default=1)
    p.add_argument('--pivot-row',type=int,default=0)
    p.add_argument('--pivot-column',type=int,default=0)
    args=p.parse_args()
    panel=np.load(args.panel)[:,:args.columns].copy()
    exponent=max(0,int(np.ceil(np.log2(np.max(np.abs(panel))))))
    panel=np.ldexp(panel,-exponent)
    x,y=panel
    if args.correlation is not None:
        index=int(np.argmax(np.abs(x)))
        for _ in range(3):
            xx,yy=x.astype(float),y.astype(float)
            target=args.correlation*np.finfo(np.float32).eps*np.linalg.norm(xx)*np.linalg.norm(yy)
            y[index]=np.float32(float(y[index])+(target-xx@yy)/xx[index])
    # Three sparse coordinates create a sentinel orthogonal to x and y.
    # It fixes maxabs=1 without modifying either test row in earlier seed
    # (0,3),(1,2) or cross (0,2),(3,1); the final pair is (0,1).
    score=np.abs(x.astype(float))+np.abs(y.astype(float))
    candidates=np.argsort(score)[:128]
    best=None
    for i in candidates[:32]:
        for j in candidates[32:64]:
            mat=np.array([[x[i],x[j]],[y[i],y[j]]],float)
            if abs(np.linalg.det(mat))<1e-12:continue
            for k in candidates[64:68]:
                coeff=np.linalg.solve(mat,-np.array([x[k],y[k]],float))
                if np.max(np.abs(coeff))<=1:
                    best=(int(i),int(j),int(k),coeff);break
            if best:break
        if best:break
    assert best is not None
    sentinel=np.zeros(args.columns,np.float32)
    i,j,k,coeff=best;sentinel[i],sentinel[j],sentinel[k]=coeff[0],coeff[1],1
    block=args.block; rows=4*block; d=2*block
    pi,pj=args.pivot_row,args.pivot_column
    assert 0<=pi<block and 0<=pj<block
    a=np.zeros((rows,args.columns),np.float32)
    a[pi],a[block+pj],a[2*block]=x,y,sentinel
    root=args.artifacts;inp=root/'input';inp.mkdir(parents=True,exist_ok=True)
    a.tofile(inp/'A_batch.bin')
    reference=panel.astype(float)@panel.astype(float).T
    tol=float(np.finfo(np.float32).eps)
    expected=bool(abs(reference[0,1])>tol*np.sqrt(reference[0,0]*reference[1,1])+1e-30)
    records={}
    for name,exe in [('original',args.original),('refined',args.refined)]:
        output=root/name
        cmd=[str(exe.resolve()),str(args.device),str(rows),str(args.columns),'1','0','1',
             '--fixed-sweeps','--block',str(block),'--gram-partials','--qr','off',
             '--tol','1.1920928955078125e-7','--input-dir',str(inp.resolve()),'--output-dir',str(output.resolve())]
        run=subprocess.run(cmd,capture_output=True,text=True,timeout=180)
        (root/f'{name}.log').write_text(run.stdout+run.stderr)
        assert run.returncode==0,run.stdout+run.stderr
        gram=np.fromfile(output/'raw_gram.bin',np.float32).reshape(-1,d,d)[0]
        raw=np.fromfile(output/'raw_B.bin',np.float32).reshape(rows,-1)
        cp=(args.columns+31)//32*32
        assert raw.shape==(rows,cp)
        # These rows never take part in the measured final (0,1) update.
        assert np.array_equal(raw[2*block,:args.columns],sentinel), 'sentinel changed before the measured pair'
        threshold=np.float32(tol)*np.sqrt(np.float32(gram[pi,pi]*gram[block+pj,block+pj]))+np.float32(1e-30)
        got=bool(abs(gram[pi,block+pj])>threshold)
        error=float(abs(float(gram[pi,block+pj])-reference[0,1])/np.sqrt(reference[0,0]*reference[1,1]))
        records[name]=dict(command=cmd,executable_sha256=sha256(exe),gram=float(gram[pi,block+pj]),
                           reference_active=expected,device_active=got,normalized_error=error)
    result=dict(block=block,columns=args.columns,pivot=[pi,pj],reference_dot=float(reference[0,1]),reference_correlation=float(abs(reference[0,1])/
                np.sqrt(reference[0,0]*reference[1,1])),tolerance=tol,input_sha256=sha256(inp/'A_batch.bin'),cases=records)
    (root/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)
    assert records['refined']['device_active']==expected
    assert records['refined']['normalized_error']<1e-12


if __name__=='__main__': main()
