#!/usr/bin/env python3
"""Replay a checked full-batch case and run msprof op on the CAModel dump.

Use a separate uninstrumented run for device time. These counters describe
the CPU simulator and stay out of the hardware result table.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np

from benchmark_balance import sha
from benchmark_micro_batch import require
from check_camodel import simulate
from profile_model import count_instructions


def actors(text,files):
    parsed=re.findall(r'^\s*(core\d+\.(?:vec|cube)core\d+)\s+([\d.]+)\s+([\d.]+)\s*$',text,re.M)
    times={name:(float(d),float(t)) for name,d,t in parsed}
    vectors={k for k in times if '.vec' in k}
    require('Profiling data parse finished' in text and len(times)==len(parsed)
            and set(times)==set(files) and len(vectors)==40,'incomplete simulator team')
    data=[]
    for name,(d,t) in sorted(times.items()):
        require(0<=t<=d and d>0,'invalid simulator duration')
        info=count_instructions(files[name].read_bytes())
        counts=info.pop('counts')
        data.append(dict(actor=name,duration_us=d,running_us=t,**info,
                         pipes={k:sum(v.values()) for k,v in counts.items()},
                         barriers=sum(v.get('BAR',0) for v in counts.values())))
    return dict(actors=data,warnings=text.count('[WARN]'),
                source_line_mapping='Lack of code info' not in text)


def export(dump,root,name):
    with tempfile.TemporaryDirectory(prefix='svd-op-batch-') as work:
        proc=subprocess.run(['msprof','op','simulator','--export='+str(dump.resolve()),
                             '--output='+work],cwd=work,capture_output=True,text=True,timeout=3600)
        text=proc.stdout+'\n'+proc.stderr
        (root/(name+'.msprof.log')).write_text(text)
        if proc.returncode:
            raise RuntimeError('simulator export failed, see profiler log')
        entries=list(Path(work).glob('OPPROF_*/simulator/*/*_instr_exe_*.csv'))
        files={p.parent.name:p for p in entries}
        require(len(entries)==len(files),'multiple kernels in export')
        return actors(text,files)


def run(a):
    r=json.loads(a.checked.read_bytes())
    require(r['scope']=='camodel_full_batch' and r['generator']==sha(a.generator) and
            r['binary']==sha(a.binary) and r['script']==sha(Path(__file__).with_name('check_full_batch.py')),
            'replay build mismatch')
    c=r['source']
    n,b,seed,cond,i=(int(c[k]) for k in ('n','batch','seed','cond','case_id'))
    require(n in (8,16,24,32) and b==256 and c['dtype']=='float32' and
            c['suite']=='batch' and int(c['m'])==n,'unsupported case')
    name=f'profile_{i}'
    target=a.out/(name+'.json')
    if target.exists():
        raise FileExistsError(target)
    spec=importlib.util.spec_from_file_location('gen_matrix_batch',a.generator)
    g=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    x=g.generate_batch(n,n,b,cond,seed=seed,verbose=False)[0]
    require(x.shape==(b,n,n) and x.dtype==np.float32 and hashlib.sha256(x).hexdigest()==r['input_sha256'],
            'replay input mismatch')
    if r['solver']=='grouped':
        cmd=['graph',n,n,b,40,100,'--precision','mixed','--preset','aspect',
             '--compute-u','--compute-vt','on','--no-b-rot','--input-dir','.','--output-dir','.']
    else:
        cmd=[n,n,b,'--compute-q','--repeat',1,'--max-sweeps',200,
             '--tol','1.1920929e-7','--sort','--input-dir','.','--output-dir','.']
    require(cmd==r['params'],'replay flags mismatch')
    with tempfile.TemporaryDirectory(prefix='svd-op-trace-') as tmp:
        folder=Path(tmp)
        src=folder/'A_batch.bin'
        x.tofile(src)
        rec=simulate(a,folder,a.out,name,cmd)
        outputs={p.name:sha(p) for p in folder.glob('*.bin') if p!=src}
        meta=json.loads((folder/'metrics.json').read_bytes())
        sweeps=meta['runs'][0]['stage3_total_sweeps'] if r['solver']=='grouped' else meta['total_sweeps']
        require(sha(src)==r['input_sha256'] and r['outputs']==outputs and
                r['sweeps']==sweeps and meta['converged'] and len(rec['model_ticks'])==1,
                'unmatched replay')
        print(name,'verified',sweeps,'sweeps, exporting',flush=True)
        report=export(folder,a.out,name)
    rec.update(scope='camodel_full_batch_profile',profiler='msprof op simulator --export',
               case_id=i,solver=r['solver'],input_sha256=r['input_sha256'],binary=r['binary'],
               sweeps=sweeps,outputs=outputs,checked_sha256=sha(a.checked),script=sha(Path(__file__)),
               **report)
    target.write_text(json.dumps(rec,indent=2,allow_nan=False)+'\n')
    print(name,'actors',len(rec['actors']),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('checked','binary','generator','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--timeout',type=int,default=18000)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    run(a)


if __name__=='__main__':
    main()
