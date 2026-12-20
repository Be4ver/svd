#!/usr/bin/env python3
"""Measure the optional sigma-only path against the legacy no-Q contract.

All calls are serialized on logical 1 (physical 7). Data are generated
per case and the temporary directory is removed after the FP64 check.
"""
import argparse
import csv
import gzip
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile

import numpy as np

from right_vectors import check_positive_rows, right_errors


def check(condition,reason):
    if not condition:
        raise ValueError(reason)


def sha(f):
    h=hashlib.sha256()
    with f.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def cases(a):
    if a.mid:
        for n in (8,16,24,32):
            for b in (96,192,384,768):
                for e in (2,4,6,8):
                    yield dict(case_id=f'mid{n}_{b}_{e}',m=n,n=n,batch=b,cond=10**e,
                               cond_exp=e,seed=39000+1000*n+b+e)
    else:
        with a.csv.open(encoding='utf-8-sig',newline='') as stream:
            for r in csv.DictReader(stream):
                if r['suite']=='batch' and (not a.case_ids or int(r['case_id']) in a.case_ids):
                    yield r


class Runner:
    def __init__(self,a):
        self.path=a.binary.resolve()
        self.proc=None
        self.guard=a.guard.resolve()
        self.replay=a.replay
        self.log=(a.out/'device.log').open('a')

    def close(self):
        if self.proc:
            self.proc.stdin.close()
            status=self.proc.wait(timeout=180)
            self.proc=None
            check(status==0,'replay failed')
        self.log.close()

    def idle(self):
        result=subprocess.run([sys.executable,str(self.guard)],stdout=self.log,stderr=subprocess.STDOUT)
        check(result.returncode==0,'physical 7 is busy')

    def run(self,cmd):
        if self.proc is None:
            self.idle()
        if not self.replay:
            subprocess.run([str(self.path),*cmd],stdout=self.log,stderr=subprocess.STDOUT,
                           check=True,timeout=120)
            return
        check(all(not any(c.isspace() for c in s) for s in cmd),'replay requires single-token paths')
        if self.proc is None:
            self.proc=subprocess.Popen([str(self.path)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                                       stderr=self.log,text=True,bufsize=1)
        # No other listed worker or observed core activity between groups.
        info=subprocess.check_output(['npu-smi','info'],text=True,timeout=20)
        header,processes=info.split('Process id',1)
        device=header.split('910B3')[-1]
        check('0000:42:00.0' in device and int(device.split('0000:42:00.0')[1].split('|')[1].split()[0])==0,
              'unexpected physical 7 activity')
        for line in processes.splitlines():
            fields=line.replace('|',' ').split()
            if fields and fields[0]=='7':
                check(len(fields)>2 and fields[2]==str(self.proc.pid),'concurrent NPU process')
        self.proc.stdin.write(' '.join(cmd)+'\n')
        self.proc.stdin.flush()
        for line in self.proc.stdout:
            if line.strip()=='DONE':
                return
            self.log.write(line)
        raise RuntimeError('replay terminated before completion')


def measure(a,runner,data,n,b,mode):
    # Use the same output directory to exercise stale-factor removal.
    cmd=[str(n),str(n),str(b),'--device','1','--max-sweeps','200','--tol','1.1920929e-7',
         '--sort','--repeat','13','--input-dir',str(data),'--output-dir',str(data)]
    if mode=='values':
        cmd+=['--values-only']
    elif mode=='withU':
        cmd+=['--compute-q']
    runner.run(cmd)
    m=json.loads((data/'metrics.json').read_text())
    files={'A_batch.bin','sigma.bin'}
    if mode!='values':
        files.update(('Vt.bin','B_rot.bin'))
    if mode=='withU':
        files.update(('Q.bin','Q_order.bin'))
    check({path.name for path in data.glob('*.bin')}==files,f'incorrect {mode} files')
    check(m['completed_matrices']==b and m['compute_q']==(mode=='withU') and m['converged']
          and m['values_only']==(mode=='values') and m['compute_vt']==(mode!='values')
          and m['emit_b_rot']==(mode!='values') and m['kernel_launches_per_run']==1
          and m['sort_enabled'] and len(m['stream_ms'])==13 and m['launch_aiv']==40
          and all(math.isfinite(x) and x>0 for x in m['stream_ms']),'metrics or convergence')
    result={k:m[k] for k in ('stream_ms','sweeps','total_sweeps','schedule','launch_aic',
            'launch_aiv','phase_cycles','completed_matrices','converged','values_only','compute_vt',
            'compute_q','emit_b_rot','max_remaining_rotations','l2_plan')}
    result['vt_normalization']=m.get('vt_normalization','legacy')
    if mode!='values':
        # Measure the entire right factor. The historical orthogonality
        # mask skipped rows below 1e-5 of the largest singular value.
        def load(key,shape,dtype=np.float32):
            return np.fromfile(data/(key+'.bin'),dtype).reshape(shape)
        result['vt_sha256']=sha(data/'Vt.bin')
        full=mode=='withU'
        stats=right_errors(load('sigma',(b,n)),load('Vt',(b,n,n)),
                           load('B_rot',(b,n,n)) if full else None,
                           load('Q_order',(b,n),np.int32) if full else None)
        if result['vt_normalization']=='positive_norm':
            check_positive_rows(stats)
        result['right_errors']=stats
    result['sigma_sha256']=sha(data/'sigma.bin')
    result['median_ms']=median(m['stream_ms'][3:])
    return result


def errors(x,sigma):
    check(np.isfinite(sigma).all() and (sigma>=0).all() and (np.diff(sigma,axis=1)<=0).all(),
          'invalid sorted spectrum')
    parts=[]
    for lo in range(0,len(x),256):
        ref=np.linalg.svd(x[lo:lo+256].astype('f8'),compute_uv=False)
        parts.append(np.abs(sigma[lo:lo+256]-ref)/np.maximum(ref,1e-300))
    relative=np.concatenate(parts)
    return dict(s_mean=float(relative.mean()),s_max=float(relative.max()),
                smin_rel_p50=float(np.median(relative[:,-1])),smin_rel_max=float(relative[:,-1].max()))


def evaluate(a,g,runner,r,identity):
    name=str(r['case_id'])
    path=a.out/'cases'/(name+'.json')
    n,b,cond,seed=(int(r[k]) for k in ('n','batch','cond','seed'))
    check(int(r['m'])==n and n in (8,16,24,32) and 1<=b<=16384,'invalid input')
    if path.exists():
        prev=json.loads(path.read_text())
        check(prev['source']==r and prev['identity']==identity,'stale result')
        return
    with tempfile.TemporaryDirectory(prefix='svd-values-') as root:
        target=Path(root)
        x=g.generate_batch(n,n,b,cond,seed=seed,verbose=False)[0]
        check(x.shape==(b,n,n) and x.dtype==np.float32,'invalid generated input')
        src=target/'A_batch.bin'
        x.tofile(src)
        modes=['withU','noU','values'] if a.with_u or a.mid else ['noU','values']
        if (seed^(seed>>1))&1:
            modes.reverse()
        item=dict(identity=identity,source=r,input_sha256=sha(src),modes={})
        for mode in modes:
            item['modes'][mode]=measure(a,runner,target,n,b,mode)
            if mode=='values':
                sigma=np.fromfile(target/'sigma.bin',dtype='f4').reshape(b,n)
        ref=item['modes']['noU']
        values=item['modes']['values']
        check(all(ref[k]==values[k] for k in ('sigma_sha256','sweeps','total_sweeps','schedule')),
              f'{name} values-only changed the spectrum or the Jacobi trajectory')
        check(sha(src)==item['input_sha256'],'input modified')
        check(hashlib.sha256(sigma.tobytes()).hexdigest()==values['sigma_sha256'],'invalid spectrum')
        item['accuracy']=errors(x,sigma)
        tmp=path.with_suffix('.part')
        tmp.write_text(json.dumps(item,sort_keys=True,allow_nan=False)+'\n')
        tmp.replace(path)
        print(name,ref['median_ms'],values['median_ms'],flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('binary','generator','csv','guard','out'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--replay',action='store_true')
    p.add_argument('--with-u',action='store_true')
    group=p.add_mutually_exclusive_group()
    group.add_argument('--case-ids',type=int,nargs='+')
    group.add_argument('--mid',action='store_true')
    a=p.parse_args()
    os.umask(0o077)
    (a.out/'cases').mkdir(exist_ok=True,parents=True)
    spec=importlib.util.spec_from_file_location('gen_matrix_batch',a.generator)
    g=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    selected=list(cases(a))
    check(len(selected)==(64 if a.mid else len(set(a.case_ids)) if a.case_ids else 240),
          'unexpected case count')
    identity=dict(binary=sha(a.binary),generator=sha(a.generator),csv=sha(a.csv),
                  replay=a.replay,with_u=a.with_u,mid=a.mid,source=sha(Path(__file__)),
                  right_validator=sha(Path(__file__).with_name('right_vectors.py')),
                  warmups=3,hot=10,physical=7,logical=1)
    runner=Runner(a)
    try:
        for row in selected:
            evaluate(a,g,runner,row,identity)
    finally:
        runner.close()
    blob=b''.join((a.out/'cases'/(str(r['case_id'])+'.json')).read_bytes() for r in selected)
    (a.out/'samples.jsonl.gz').write_bytes(gzip.compress(blob,mtime=0))
    print('verified',len(selected),'cases',flush=True)


if __name__=='__main__':
    main()
