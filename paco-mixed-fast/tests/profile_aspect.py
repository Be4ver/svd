#!/usr/bin/env python3
"""Profile the exact mixed path selected by a normal solve on physical NPU 7."""
import argparse
import csv
import json
import os
from pathlib import Path
import re
import shutil
from statistics import mean
import subprocess
import tempfile

from balance_guard import run_cli
from benchmark_aspect import OUTPUTS, inspect, parse_variant, verify_variant
from benchmark_balance import cases_from_csv, make_input, sha
from profile_fast import pipes
from validate_mixed import preflight


def order(metrics,kind='profiler'):
    if kind=='right':
        if not metrics.get('compensated_right64') or metrics.get('stage3_pair_schedule')!='aiv_ring':
            raise ValueError('no compensated short-side product')
        if metrics.get('parallel_tail64'):
            if metrics['rows']<metrics['cols']:
                return 'mp_vlow',['refine_tail64','right_product64']
            return 'mp_vlow',['refine_and_product64']
        return 'mp_vlow',['right_product64']
    if metrics['algorithm']=='aiv_givens_compensated':
        if kind in ('projection','qr','basis','panel'):
            raise ValueError('a micro solve has no separate projection or QR kernels')
        return 'mp_micro',['micro']
    if kind=='projection':
        if metrics['tall_product']=='packed-columns':
            return 'mp_projection',['pack_left','pack_right','merge_planes']
        if metrics['tall_product']=='packed':
            return 'mp_projection',['pack_left','pack_right','merge_digits']
        if metrics['tall_product'] in ('stacked','columns'):
            return 'mp_projection',['encode_right','encode_left','merge_planes']
        digits=metrics['refresh_digits']
        if digits not in (6,7,10):
            raise ValueError('unexpected mixed projection')
        return 'mp_projection',['encode_right','encode_left']+[f'add_digit_{i}' for i in range(digits)]
    ring=metrics.get('stage3_pair_schedule')=='aiv_ring'
    if ring and kind not in ('qr','basis','panel'):
        return 'mp_micro',['jacobi64']
    phases,panels=[],[]
    def append_qr(which,single):
        parts=metrics.get('tsqr_leaves',1)
        if parts>1:
            if single or parts>4:
                raise ValueError('unexpected TSQR layout')
            phases.extend(f'{which}_leaf_{i}' for i in range(parts))
            phases.append(which+'_root')
        else:
            (panels if single else phases).append(which)
    append_qr('input_qr',metrics.get('input_qr_single_panel'))
    separate=[]
    basis=separate if metrics.get('basis_input_transposed') else phases
    from_qr=metrics['seed_precision']=='qr'
    if not from_qr and metrics['seed_precision']!='none':
        phases.append('seed')
    for step in range(1,metrics['projection_steps']+1):
        if step!=1 or not from_qr:
            basis.append('basis_qr_'+str(step))
        if step==metrics['refresh_after'] and metrics['refresh_side']=='right':
            basis.append('right_qr')
            if metrics.get('tall_final')!='direct':
                append_qr('left_qr',metrics.get('left_qr_single_panel'))
    if kind=='panel':
        if not panels:
            raise ValueError('no single-panel QR launches')
        return 'mp_panel_qr',panels
    if kind=='basis':
        if not separate:
            raise ValueError('no separate basis QR launches')
        return 'mp_basis_qr',separate
    if not ring:
        phases.append('jacobi')
    return 'blocked_jacobi_fused',phases


def read_profile(info,kernel):
    if kernel in ('blocked_jacobi_fused','mp_basis_qr','mp_panel_qr'):
        return pipes(info)
    # Standalone vector kernels have no Cube endpoints. Include all lanes
    # in summaries of projection work, even if a tail leaves some idle.
    with info.open(newline='') as f:
        basic,=list(csv.DictReader(f))
    actors=40 if kernel in ('mp_projection','mp_vlow') else 1
    if basic['Device Id']!='1' or int(basic['Block Dim'])!=actors:
        raise ValueError('unexpected vector topology')
    pipeline=info.with_name(info.name.replace('OpBasicInfo','PipeUtilization'))
    with pipeline.open(newline='') as f:
        entries=list(csv.DictReader(f))
    if len(entries)!=actors:
        raise ValueError('incomplete vector pipe counters')
    result=dict(duration_us=float(basic['Task Duration(us)']),actors=actors)
    for key in entries[0]:
        if not key or not key.endswith(('_time(us)','_ratio','_cycles')):
            continue
        values=[float(r[key]) for r in entries if r[key] not in ('NA','','N/A',None)]
        if not values:
            continue
        if len(values)!=actors:
            raise ValueError('partial vector counters for '+key)
        result[key]=mean(values)
        if actors>1:
            result['max_'+key]=max(values)
    return result


def sequence(files):
    """Use numeric launch directories on CANN 8.2, which can omit Task Id."""
    if len(files)==1:
        return files
    info=[]
    for f in files:
        with f.open(newline='') as fp:
            info.append(next(csv.DictReader(fp)))
    for key in ('Task Id','Task ID','TaskID','Task Start Time(us)','Start Time(us)'):
        try:
            ids=[float(row[key]) for row in info]
        except (KeyError,TypeError,ValueError):
            continue
        if len(set(ids))==len(files):
            return [f for _,f in sorted(zip(ids,files))]
    numbers=[list(map(int,re.findall(r'\d+',str(f.parent)))) for f in files]
    for ids in zip(*numbers):
        if sorted(ids)==list(range(min(ids),min(ids)+len(files))):
            return [f for _,f in sorted(zip(ids,files))]
    raise ValueError('cannot establish kernel order from counters or launch directories')


def check_replay(log,normal,metrics):
    """Reject intermediate application replays that differ from the normal run."""
    want=normal['metrics']
    if want['algorithm']=='aiv_givens_compensated':
        return
    keys=('stage1_sweeps','stage3_sweeps','guarded_qr_status','refined_tail_rows')
    target=tuple(want['runs'][0].get(k,0) for k in keys)
    if any(tuple(t.get(k,0) for k in keys)!=target for t in metrics['runs']):
        raise ValueError('profile changed the Jacobi or QR path')
    pattern=r'run=\d+\s+seed=(\d+)\s+projections=(\d+)\s+high=(\d+)\s+converged=(\d+)'
    reports=[tuple(map(int,row)) for row in re.findall(pattern,log)]
    if not reports or any(row!=(target[0],want['projection_steps'],target[1],1) for row in reports):
        raise ValueError('inconsistent application replay '+str(reports))


def capture(a,out,data,source,variant,binary,kind):
    m,n=int(source['m']),int(source['n'])
    name,options=variant
    mode=a.mode
    want_u,want_vt=OUTPUTS[mode]
    folder=out/name/mode/kind
    folder.mkdir(parents=True,mode=0o700,exist_ok=False)
    with tempfile.TemporaryDirectory(prefix='svd-profile-') as tmp:
        dest=Path(tmp)
        cmd=[str(binary.resolve()),'1',str(m),str(n),'1','40','100','--precision','mixed',
             '--input-dir',str(data),'--output-dir',tmp,'--no-b-rot',
             '--compute-vt','on' if want_vt else 'off']
        if want_u:
            cmd.append('--compute-u')
        cmd+=options
        with (folder/'run.log').open('w') as log:
            preflight(log)
            if kind=='real':
                run_cli(cmd+['--repeat','4'],log)
                result,_=inspect(data,dest,m,n,mode,int(source['case_id']),4,None)
                verify_variant(result['metrics'],options)
                (folder/'timing.json').write_text(json.dumps(result,indent=2,allow_nan=False))
            else:
                normal=json.loads((folder.parent/'real/timing.json').read_text())
                kernel,stages=order(normal['metrics'],kind)
                if kind=='trace':
                    if kernel=='mp_micro':
                        raise ValueError('a single AIV has no block-pair counters')
                    cmd+=['--profile-stage3']
                else:
                    cmd=['msprof','op','--replay-mode=application','--aic-metrics=PipeUtilization',
                         '--warm-up=0','--launch-count='+str(len(stages)),'--kernel-name='+kernel,
                         '--output='+str(folder/'op')]+cmd
                subprocess.run(cmd,check=True,stdout=log,stderr=subprocess.STDOUT,timeout=1200)
                actual={f.name:sha(f) for f in dest.glob('*.bin')}
                if actual!=normal['output_sha256']:
                    raise ValueError(f'{name} profile changed the result')
                metrics=json.loads((dest/'metrics.json').read_text())
                check_replay((folder/'run.log').read_text(),normal,metrics)
                verify_variant(metrics,options)
                if not metrics['converged'] or order(metrics,kind)!=(kernel,stages):
                    raise ValueError('profile changed the selected path')
                if kind=='trace':
                    for file in dest.glob('stage?_profile.csv'):
                        shutil.copy2(file,folder/file.name)
                    if not (folder/'stage3_profile.csv').is_file():
                        raise ValueError('missing stage 3 counters')
                else:
                    files=sorted(folder.rglob('OpBasicInfo*.csv'))
                    if len(files)!=len(stages):
                        raise ValueError(f'{len(stages)} kernels expected, got {len(files)}')
                    files=sequence(files)
                    results=[]
                    for i,(stage,info) in enumerate(zip(stages,files)):
                        detail=dict(index=i,stage=stage,**read_profile(info,kernel))
                        results.append(detail)
                        for f in (info,info.with_name(info.name.replace('OpBasicInfo','PipeUtilization'))):
                            shutil.copy2(f,folder/(str(i)+'_'+f.name))
                    (folder/'summary.json').write_text(json.dumps(results,indent=2))
            shutil.copy2(dest/'metrics.json',folder/'metrics.json')
            record=dict(binary_sha256=sha(binary),input_sha256=sha(data/'A_batch.bin'),
                        source=source,options=options,mode=mode,kind=kind,
                        output_sha256={f.name:sha(f) for f in dest.glob('*.bin')})
            (folder/'command.json').write_text(json.dumps(record,indent=2))
        print(folder,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('binary','csv','generator','out'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--diag',type=Path)
    p.add_argument('--details',action='store_true',
                   help='also profile projection and separate QR kernels, including the 64-row AIV path')
    p.add_argument('--parts',nargs='+',choices=('profiler','qr','basis','panel','projection','right'),
                   help='collect selected kernel families, checking against an ordinary solve')
    p.add_argument('--case-ids',type=int,nargs='+',required=True)
    p.add_argument('--variant',action='append',type=parse_variant)
    p.add_argument('--mode',choices=OUTPUTS,default='withU')
    a=p.parse_args()
    if a.details and a.parts:
        p.error('choose full details or selected parts')
    os.umask(0o077)
    for case,row in cases_from_csv(a.csv,a.case_ids):
        with tempfile.TemporaryDirectory(prefix='profile-input-') as tmp:
            data=Path(tmp)
            make_input(case,data,a.generator,None)
            out=a.out.resolve()/row['case_id']
            for variant in a.variant or [('auto',[])]:
                for kind in ['real',*(a.parts or ['profiler'])]:
                    capture(a,out,data,row,variant,a.binary,kind)
                real=json.loads((out/variant[0]/a.mode/'real/timing.json').read_text())
                if a.details and real['metrics']['algorithm']!='aiv_givens_compensated':
                    if real['metrics'].get('stage3_pair_schedule')=='aiv_ring' and order(real['metrics'],'qr')[1]:
                        capture(a,out,data,row,variant,a.binary,'qr')
                    if real['metrics'].get('basis_input_transposed'):
                        capture(a,out,data,row,variant,a.binary,'basis')
                    if real['metrics'].get('input_qr_single_panel') or real['metrics'].get('left_qr_single_panel'):
                        capture(a,out,data,row,variant,a.binary,'panel')
                    capture(a,out,data,row,variant,a.binary,'projection')
                    if real['metrics'].get('compensated_right64'):
                        capture(a,out,data,row,variant,a.binary,'right')
                if a.diag and order(real['metrics'])[0]!='mp_micro':
                    capture(a,out,data,row,variant,a.diag,'trace')


if __name__=='__main__':
    main()
