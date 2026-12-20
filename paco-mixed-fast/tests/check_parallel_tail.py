#!/usr/bin/env python3
"""Compare both short-side corrections on exactly the same R and V in CAModel."""
import argparse
import json
import math
from pathlib import Path
import re
import tempfile

import numpy as np

from benchmark_aspect import accuracy, cases_from_csv, raw, reference, sha
from benchmark_balance import make_input
from check_camodel import simulate
from reference_projection import project


def check(a,case,row):
    m,n = int(row['m']),int(row['n'])
    if n!=64 or m<=n:
        raise ValueError('requires a 64-column rectangular input')
    with tempfile.TemporaryDirectory(prefix='compare-tail-') as d:
        data=Path(d)
        make_input(case,data,a.generator,None)
        ref=reference(data,m,n)
        matrix=data/'A_batch.bin'
        info=dict(case=case,sha256=sha(matrix),binary=sha(a.binary),
                  generator=sha(a.generator),scope='simulator_only',mode='tail64')
        x=ref[0].astype('f4')
        exponent=math.frexp(float(np.abs(x).max()))[1]
        scale=math.ldexp(1.,exponent)
        x/=scale
        seed=np.linalg.qr(x,mode='r')
        v=np.linalg.qr(seed.T)[0]
        base,r=np.linalg.qr(project(v,x.T))
        r.tofile(matrix)
        v.tofile(data/'init.bin')
        info.update(triangle=sha(matrix),basis=sha(data/'init.bin'))
        for wide in a.wide:
            match=None
            for parallel in (0,1):
                name=f"{row['case_id']}_{wide}_{parallel}"
                print('checking',name,flush=True)
                run=data/name
                run.mkdir()
                r.tofile(run/'A_batch.bin')
                v.tofile(run/'init.bin')
                params=['tail64',n,n,parallel,wide,0,exponent]
                record=simulate(a,run,a.out,name,params)
                status=re.findall(r'tail64 sweeps=(\d+) refined=(\d+)',(a.out/(name+'.log')).read_text())
                if len(status)!=1:
                    raise RuntimeError('missing short-side status')
                sweeps,kept=map(int,status[0])
                result=np.array(raw(run/'result.bin',(n,n)))
                jt=np.array(raw(run/'Q.bin',(n,n)))
                raw(run/'Vt.bin',(n,n))
                s=np.array(raw(run/'sigma.bin',(n,)))
                metrics=accuracy(ref,s,base@jt.T,result.T if wide else result)
                outputs={k:sha(run/k) for k in ('sigma.bin','Q.bin','Vt.bin','result.bin')}
                record.update(info,outputs=outputs,metrics=metrics,sweeps=sweeps,refined=kept)
                (a.out/(name+'.json')).write_text(json.dumps(record,allow_nan=False)+'\n')
                if (not 0<=kept<=8 or not 0<sweeps<=100 or
                    not np.all(s[:-1]>=s[1:]) or not s[-1]>0 or
                    metrics['uv_sign_mismatches'] or
                    any(not 0<=metrics[k]<5e-5 for k in
                        ('s_max','u_orth','v_orth','reconstruction'))):
                    raise ValueError('invalid short-side factors')
                if parallel and match!=(outputs,sweeps,kept):
                    raise ValueError('changed parallel refinement result')
                match=outputs,sweeps,kept
                print(name,sweeps,kept,record['model_ticks'],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('binary','generator','csv','out'):
        p.add_argument('--'+arg,type=Path,required=True)
    p.add_argument('--case-ids',nargs='+',type=int,required=True)
    p.add_argument('--wide',nargs='+',type=int,choices=(0,1),default=[0,1])
    p.add_argument('--timeout',type=int,default=1800)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    for case,row in cases_from_csv(a.csv,a.case_ids):
        check(a,case,row)


if __name__=='__main__':
    main()
