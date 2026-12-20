#!/usr/bin/env python3
"""Join msprof op pipe activity and separate diagnostic counters by kernel and actor."""
import argparse
import csv
from collections import defaultdict
import io
import json
import math
from pathlib import Path
from statistics import mean, pstdev

from export_profiles import fractions
from profile_fast import pipes

ROOT=Path(__file__).resolve().parents[1]


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def rows(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def plan(jobs,sweep,schedule,passes=0,width=0,compact=False,grow=False):
    """Enumerate the actual number of physical slots per AIV in one sweep."""
    full=2*jobs-1
    require(schedule in ('balanced','sweep','static') and jobs>0,'unknown pairing plan')
    require(not compact or (passes>0 and 0<width<jobs),'invalid compact width')
    require(not grow or compact,'growth requires compact scheduling')
    def radius(s):
        shift=max(0,min(3,passes-1)-s) if grow else 0
        return max(1,width>>shift)
    early=min(sweep,passes) if compact else 0
    epoch=2*sum(radius(s) for s in range(early))+full*(sweep-early)
    rounds=2*radius(sweep) if compact and sweep<passes else full
    balanced=schedule=='balanced'
    length=jobs*rounds if balanced else jobs
    first=jobs*(epoch if balanced else sweep if schedule=='sweep' else 0)
    work=[]
    for w in range(40):
        rank=(w//2+(w%2)*20-first)%40
        work.append(((length+39-rank)//40)*(1 if balanced else rounds))
    require(sum(work)==jobs*rounds,'incorrect assigned count')
    return epoch,rounds,work


def ratio(x):
    return '' if x is None else round(100*x,5)


def imbalance(values):
    return round(max(values)/mean(values),6) if sum(values) else ''


def aggregate(name,stage,metrics,trace,info):
    key='stage'+str(stage)
    m,n=metrics['rows'],metrics['cols']
    block=metrics[key+'_block']
    jobs=(min(m,n)+2*block-1)//(2*block)
    schedule=metrics[key+'_pair_schedule']
    passes=metrics.get('band_sweeps',0) if stage==3 else 0
    width=metrics.get('band_width',0) if stage==3 else 0
    layout=metrics.get('band_layout','scan') if stage==3 else 'scan'
    require(layout in ('scan','compact','grow'),'unknown band layout')
    compact=layout in ('compact','grow')
    fused=stage==3 and metrics.get('fused_skip',False)
    sweeps=metrics['runs'][0][key+'_sweeps']
    pipe=pipes(info)
    require(0<pipe['duration_us']<math.inf and sweeps>passes,'invalid kernel duration or convergence')
    raw=rows(info.with_name(info.name.replace('OpBasicInfo','PipeUtilization')))
    expected={(i,kind) for i in range(20) for kind in ('cube0','vector0','vector1')}
    require(len(raw)==60 and {(int(r['block_id']),r['sub_block_id']) for r in raw}==expected,
            'incomplete or duplicate pipe endpoints')
    cubes={int(r['block_id']):r for r in raw if r['sub_block_id']=='cube0'}
    table=rows(trace)
    counters={(int(r['sweep']),r['actor'],int(r['index'])):r for r in table}
    require(all(r['rep']=='0' for r in table) and len(counters)==len(table)==60*sweeps,
            'invalid actor/sweep records')
    ident=dict(case=name,stage=key,rows=m,cols=n,block=block,schedule=schedule,passes=passes,
               layout=layout if passes else 'full',width=width)
    per_sweep=[]
    actors=[defaultdict(int) for _ in range(20)]
    for s in range(sweeps):
        epoch,count,work=plan(jobs,s,schedule,passes,width,compact,layout=='grow')
        report=[]
        for i in range(20):
            cube=counters[s,'aic',i]
            lanes=[counters[s,'aiv',2*i+j] for j in range(2)]
            report.extend([cube,*lanes])
            calls=0
            for j,r in enumerate(lanes):
                compute=int(r['aiv_pairs_computed'])
                require(compute==int(r['aiv_parameters_calls'])==int(r['aiv_pair_result_calls']) and
                        compute+int(r['aiv_pairs_skipped'])==work[2*i+j] and
                        int(r['aiv_mailbox_publish_calls'])==work[2*i+j]+(compute if fused else work[2*i+j]),
                        'wrong lane ownership')
                calls+=compute
            slots=work[2*i]+work[2*i+1]
            updates=int(cube['aic_apply_b_job_calls'])
            q=int(cube['aic_q_update_calls'])
            partial=int(cube.get('aic_cross_gram_calls') or 0)
            stored=int(cube.get('aic_diagonal_store_pairs') or 0)
            require(calls==int(cube['aic_gram_job_calls']) and updates==int(cube['aic_positive_apply_requests'])
                    and updates<=calls and updates+int(cube['aic_negative_apply_requests'])==slots
                    and q in (0,updates) and int(cube['aic_q_version_advances']) in (0,slots)
                    and 0<=partial+stored<=calls and (not partial or s>=max(passes,1))
                    and (not stored or s>=passes),'inconsistent AIC request or cache counters')
            for k,v in dict(slots=slots,grams=calls,updates=updates,q_updates=q,cross=partial,stores=stored).items():
                actors[i][k]+=v
        aic=[r for r in report if r['actor']=='aic']
        for r in report:
            prefix=r['actor']+'_'
            values=[int(v) for k,v in r.items() if k.startswith(prefix) and k.endswith('_cycles') and
                    not k.endswith('_total_cycles')]
            require(min(values)>=0 and sum(values)==int(r[prefix+'total_cycles']),'unbalanced cycles')
        per_sweep.append(dict(**ident,sweep=s,epoch=epoch,rounds=count,slots=sum(work),
            grams=sum(int(r['aic_gram_job_calls']) for r in aic),
            updates=sum(int(r['aic_apply_b_job_calls']) for r in aic),
            **fractions(report,'aic'),**fractions(report,'aiv')))
    by_core=[]
    for i,a in enumerate(actors):
        timing=float(cubes[i]['aic_cube_time(us)']) if pipe['use_pipe_ratios'] else ''
        by_core.append(dict(**ident,core=i,**a,cube_us=timing))
    aic=fractions(table,'aic')
    aiv=fractions(table,'aiv')
    cube_times=[r['cube_us'] for r in by_core]
    summary=dict(**ident,sweeps=sweeps,msprof_duration_us=pipe['duration_us'],
                 cube_pct=ratio(pipe['aic_cube_ratio']),vector_pct=ratio(pipe['aiv_vec_ratio']),
                 cube_peak_over_mean=imbalance(cube_times) if pipe['use_pipe_ratios'] else '')
    for k in ('slots','grams','updates','q_updates','cross','stores'):
        counts=[r[k] for r in by_core]
        summary[k]=sum(counts)
        if k in ('slots','grams','updates'):
            summary[k+'_min']=min(counts)
            summary[k+'_max']=max(counts)
            summary[k+'_peak_over_mean']=imbalance(counts)
            summary[k+'_cv']=round(pstdev(counts)/mean(counts),6) if sum(counts) else ''
    for key,val in {**aic,**aiv}.items():
        summary[key.removesuffix('_fraction')+'_pct']=ratio(val)
    return summary,per_sweep,by_core


def read_json(path):
    return json.loads(path.read_text())


def inputs(root,legacy):
    if legacy:
        for d in sorted(root.glob('*/auto')):
            op=d/'msprof/mixed'
            trace=d/'internal/mixed'
            infos=sorted(op.glob('*/OpBasicInfo.csv'))
            yield d.parent.name,trace,op,{1:infos[1],3:infos[-1]}
    else:
        for trace in sorted(root.glob('*/*/*/trace')):
            op=trace.parent/'profiler'
            info={}
            normal=read_json(trace.parent/'real/command.json')
            for path in (op,trace):
                captured=read_json(path/'command.json')
                require(all(normal[k]==captured[k] for k in ('input_sha256','output_sha256','source','options','mode')),
                        'unmatched diagnostic and release jobs')
            for item in read_json(op/'summary.json'):
                if item['stage'] in ('jacobi','seed'):
                    f,=op.glob(str(item['index'])+'_OpBasicInfo*.csv')
                    info[3 if item['stage']=='jacobi' else 1]=f
            require(3 in info,'missing blocked FP32 kernel')
            yield trace.parent.relative_to(root).as_posix(),trace,op,info


def export(root,legacy):
    data={'kernel.csv':[],'sweeps.csv':[],'cores.csv':[]}
    for name,trace,op,info in inputs(root,legacy):
        metrics=read_json(trace/'metrics.json')
        production=read_json(op/'metrics.json')
        for key in ('rows','cols','batch','compute_u','compute_vt','band_layout','band_width','band_sweeps',
                    'stage1_pair_schedule','stage3_pair_schedule','stage1_block','stage3_block','projection_steps'):
            require(metrics.get(key)==production.get(key),'profile config mismatch '+key)
        for stage,item in sorted(info.items()):
            k=f'stage{stage}_sweeps'
            require(metrics['runs'][0][k]==production['runs'][0][k],'profile sweep mismatch')
            head,per_sweep,actors=aggregate(name,stage,metrics,trace/f'stage{stage}_profile.csv',item)
            data['kernel.csv'].append(head)
            data['sweeps.csv']+=per_sweep
            data['cores.csv']+=actors
    require(data['kernel.csv'],'no matching hardware profiles')
    output={}
    for name,records in data.items():
        dest=io.StringIO()
        writer=csv.DictWriter(dest,fieldnames=list(records[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)
        output[name]=dest.getvalue().encode()
    return output


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,help='profile_aspect.py output. Defaults to archived balance profiles.')
    p.add_argument('--out',type=Path)
    p.add_argument('--write',action='store_true')
    a=p.parse_args()
    if a.root and not a.out:
        p.error('new profiles need a separate --out')
    out=a.out or ROOT/'evidence/aspect/baseline/profile'
    for name,content in export(a.root or ROOT/'evidence/balance/profiles_gpu',a.root is None).items():
        path=out/name
        if a.write:
            out.mkdir(exist_ok=True,parents=True)
            path.write_bytes(content)
        require(path.read_bytes()==content,'stale '+name)
        print(name,len(content.splitlines())-1,'verified')
