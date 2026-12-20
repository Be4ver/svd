#!/usr/bin/env python3
"""Check a small-matrix run before using msprof op or a launch timeline.

Counters describe the instrumented run only. Device latency comes from a
separate uninstrumented benchmark. No matrix files are kept on exit.
"""
import argparse
import csv
import importlib.util
import json
import math
import os
from pathlib import Path
import shlex
import shutil
from statistics import mean, median
import subprocess
import tempfile

import numpy as np

from balance_guard import run_cli
from benchmark_balance import sha
from benchmark_micro_batch import entries, require
from validate_mixed import preflight


def vector_actors(path,kernel):
    with path.open(newline='') as f:
        single,=list(csv.DictReader(f))
    require(single['Device Id']=='1' and int(single['Block Dim'])==40 and
            single['Op Name'].startswith(kernel) and float(single['Task Duration(us)'])>0,
            'unexpected op or device')
    pipe=path.with_name(path.name.replace('OpBasicInfo','PipeUtilization'))
    with pipe.open(newline='') as f:
        points=list(csv.DictReader(f))
    require(len(points)==40 and len({(r['block_id'],r['sub_block_id']) for r in points})==40,
            'expected all 40 vector workers')
    result=dict(duration_us=float(single['Task Duration(us)']),actors=40)
    for k in ('aiv_time(us)','aiv_total_cycles','aiv_vec_ratio','aiv_scalar_ratio',
              'aiv_mte2_ratio','aiv_mte3_ratio','aiv_icache_miss_rate'):
        values=[float(p[k]) for p in points]
        require(all(math.isfinite(x) and x>=0 for x in values),'invalid '+k)
        result.update({k:mean(values),'min_'+k:min(values),'max_'+k:max(values)})
    result['mean_over_max']=result['aiv_time(us)']/result['max_aiv_time(us)']
    return result,pipe


def timeline(path,kernel,count):
    with path.open(newline='',encoding='utf-8-sig') as f:
        raw=list(csv.DictReader(f))
    rows=[r for r in raw if r['Op Name'].startswith(kernel)]
    require(len(rows)==count and all(int(r['Device_id'])==1 and int(r['Block Dim'])==40 for r in rows),
            'incomplete task timeline')
    rows.sort(key=lambda r:float(r['Task Start Time(us)']))
    origin=float(rows[0]['Task Start Time(us)'])
    result=[]
    prev=None
    for i,r in enumerate(rows):
        start=float(r['Task Start Time(us)'])
        duration=float(r['Task Duration(us)'])
        require(duration>0 and (prev is None or start>=prev-1.),'overlapping serialized launches')
        result.append(dict(iteration=i,start_us=start-origin,task_us=duration,
                           wait_us=float(r['Task Wait Time(us)']),
                           previous_end_to_start_us=None if prev is None else start-prev,
                           vector_ratio=float(r['aiv_vec_ratio']),scalar_ratio=float(r['aiv_scalar_ratio'])))
        prev=start+duration
    return dict(launches=result,task_median_us=median(x['task_us'] for x in result[1:]))


def args_for(path,data,dest,route,n,b,mode,count):
    flags=['--repeat',str(count),'--input-dir',str(data),'--output-dir',str(dest)]
    if route=='batch':
        cmd=[str(path),str(n),str(n),str(b),'--device','1','--max-sweeps','200',
             '--tol','1.1920929e-7','--sort']
        if mode=='withU':
            cmd.append('--compute-q')
        if mode=='values':
            cmd.append('--values-only')
    else:
        cmd=[str(path),'1',str(n),str(n),str(b),'40','100','--precision','mixed',
             '--no-b-rot','--preset','aspect','--compute-vt','on' if mode=='withU' else 'off']
        if mode=='withU':
            cmd.append('--compute-u')
    return cmd+flags


def signature(dest,n,b,route,mode,count):
    meta=json.loads((dest/'metrics.json').read_text())
    with_u=mode=='withU'
    require(meta['converged'] and len(meta['stream_ms'])==count,'did not converge')
    files={'sigma.bin'}
    if with_u:
        files.update(('Q.bin','Q_order.bin','Vt.bin'))
    if route=='batch':
        if mode!='values':
            files.update(('B_rot.bin','Vt.bin'))
        require(meta['compute_q']==with_u and meta['values_only']==(mode=='values')
                and meta['completed_matrices']==b and meta['launch_aiv']==40
                and meta['launch_aic']==0 and meta['kernel_launches_per_run']==1,'wrong batch launch')
        sweeps=(meta['sweeps'],meta['total_sweeps'])
    else:
        require(meta['algorithm']=='aiv_givens_compensated' and meta['aiv']==40
                and meta['aic']==0 and meta['compute_u']==meta['compute_vt']==with_u
                and meta['rows']==meta['cols']==n and meta['batch']==b
                and all(x['converged_matrices']==b for x in meta['runs']),'wrong mixed launch')
        sweeps,={(x['stage3_sweeps'],x['stage3_total_sweeps']) for x in meta['runs']}
    observed={x.name:sha(x) for x in dest.glob('*.bin')}
    require(set(observed)==files,'unexpected set of factors')
    return dict(outputs=observed,sweeps=list(sweeps))


def run(a,g,r):
    kernel='batched_gesvdj_square' if a.route=='batch' else 'mp_micro'
    n,b=r['n'],r['batch']
    folder=a.out/a.route/r['case_id']/a.mode/a.kind
    marker=folder/'checked.json'
    identity=dict(source=r,route=a.route,kernel=kernel,kind=a.kind,mode=a.mode,
                  binary=sha(a.binary),generator=sha(a.generator),script=sha(Path(__file__)))
    if marker.exists():
        require(json.loads(marker.read_text())['identity']==identity,'different experiment')
        return
    folder.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='profile-batch-') as tmp:
        root=Path(tmp).resolve()
        x=g.generate_batch(n,n,b,r['cond'],seed=r['seed'],verbose=False)[0]
        require(x.shape==(b,n,n) and x.dtype==np.float32,'wrong input')
        x.tofile(root/'A_batch.bin')
        stamp=sha(root/'A_batch.bin')
        count=6 if a.kind=='timeline' else 1
        expected=None
        with (folder/'run.log').open('a') as log:
            for profile in [False,True]:
                dest=root/('instrumented' if profile else 'normal')
                dest.mkdir()
                cmd=args_for(a.binary.resolve(),root,dest,a.route,n,b,a.mode,count)
                preflight(log)
                if not profile:
                    run_cli(cmd,log)
                    expected=signature(dest,n,b,a.route,a.mode,count)
                    continue
                output=root/'profile'
                if a.kind=='op':
                    cmd=['msprof','op','--replay-mode=application','--aic-metrics=PipeUtilization',
                         '--warm-up=0','--launch-count=1','--kernel-name='+kernel,
                         '--output='+str(output),*cmd]
                else:
                    cmd=['msprof','--application='+shlex.join(cmd),'--task-time=on','--runtime-api=on',
                         '--aic-metrics=PipeUtilization','--output='+str(output)]
                subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=900)
                require(expected==signature(dest,n,b,a.route,a.mode,count),'profiler changed factors or sweeps')
                require(sha(root/'A_batch.bin')==stamp,'profiler changed input')
                if a.kind=='op':
                    basic,=output.rglob('OpBasicInfo*.csv')
                    details,pipe=vector_actors(basic,kernel)
                    shutil.copy2(basic,folder/'OpBasicInfo.csv')
                    shutil.copy2(pipe,folder/'PipeUtilization.csv')
                else:
                    summary,=output.rglob('op_summary*.csv')
                    details=timeline(summary,kernel,count)
                    shutil.copy2(summary,folder/'op_summary.csv')
                shutil.copy2(dest/'metrics.json',folder/'metrics.json')
                result=dict(identity=identity,input_sha256=stamp,normal=expected,profile=details)
                part=marker.with_suffix('.tmp')
                part.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
                part.replace(marker)
                print(r['case_id'],a.kind,details.get('duration_us',details.get('task_median_us')),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('generator','binary','out'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--route',choices=['batch','micro'],required=True)
    p.add_argument('--kind',choices=['op','timeline'],required=True)
    p.add_argument('--mode',choices=['withU','noU','values'],default='withU')
    p.add_argument('--orders',type=int,nargs='+',choices=[8,16,24,32],default=[32])
    p.add_argument('--batches',type=int,nargs='+',choices=[96,192,384,768],default=[96,192,384,768])
    p.add_argument('--exponent',type=int,choices=[2,4,6,8],default=4)
    a=p.parse_args()
    if a.route=='micro' and a.mode=='values':
        p.error('for mixed, use noU to request only singular values')
    a.mid=True
    a.edges=False
    spec=importlib.util.spec_from_file_location('gen_matrix_batch',a.generator)
    g=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    os.umask(0o077)
    for r in entries(a):
        if r['n'] in a.orders and r['batch'] in a.batches and r['cond_exp']==a.exponent:
            run(a,g,r)


if __name__=='__main__':
    main()
