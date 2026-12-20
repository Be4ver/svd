#!/usr/bin/env python3
"""Archive/verify an offline work study and produce paired counts, not timings."""
import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import median

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
COUNTS=('sweeps','gram','diagonal_hits','b_updates','rounds','pivots')
ERRORS=('s_mean','s_max','u_mean','u_max','v_mean','v_max','u_orth','v_orth',
        'reconstruction','av_tail_max','atu_tail_max','av_tail_norm_a','atu_tail_norm_a')
POLICIES={
    'base':(False,'circle','circle',0), 'anti':(False,'anti','anti',0),
    'norm':(True,'circle','circle',0), 'norm_anti':(True,'anti','anti',0),
    'seed_only':(False,'anti','circle',0), 'finish_only':(False,'circle','anti',0),
    'extra':(False,'circle','circle',1), 'anti_extra':(False,'anti','anti',1),
    'qr':(False,'qr','circle',0), 'qr_anti':(False,'qr','anti',0),
    'norm_qr':(True,'qr','circle',0), 'qr_extra':(False,'qr','circle',1),
}


def require(condition,reason):
    if not condition:
        raise ValueError(reason)


def verify(r,prior,source):
    i=r['case_id']
    name=r['variant']
    message=f'inconsistent work record {i} {name}'
    require(name in POLICIES and r['scope']=='cpu_work_only' and r['source_sha256']==source,message)
    require(prior['case']==r['case'] and prior['input_sha256']==r['input_sha256'],message)
    require(all(int(prior['source_row'][key])==r[key] for key in ('m','n','seed','cond_exp')),message)
    require(all(prior[key]==r[key] for key in ('seed_block','finish_block')),message)
    before=next(t for t in prior['withU'] if t['variant']=='candidate')
    require(r['previous_sweeps']==before['sweeps'][1],message)
    n,b=r['n'],r['finish_block']
    nb=2*((n+2*b-1)//(2*b))
    full=nb*(nb-1)//2
    standard=1 if n<512 else 3 if n<2048 or n>=8192 else 4
    require((r['sort'],r['seed_policy'],r['finish_policy'],r['steps']-standard)==POLICIES[name],message)
    require(len(r['active_history'])==r['sweeps'] and 1<=r['sweeps']<=40,message)
    require(r['active_history'][-1]==0 and r['converged'],message)
    require(all(0<v<=full for v in r['active_history'][:-1]),message)
    require(sum(r['active_history'])==r['b_updates'] and
            r['b_updates']<=r['rounds']<=r['pivots']<=b*r['rounds'],message)
    require(full<=r['gram']<=full*r['sweeps'] and r['b_updates']<=r['gram'],message)
    require(r['diagonal_hits']<=r['gram']-full,message)
    if n<1024 or b==16 or nb<4 or nb>256:
        require(r['diagonal_hits']==0,message)
    for key in COUNTS[1:]:
        a=r[key+'_by_core']
        require(len(a)==20 and all(type(v) is int and v>=0 for v in a) and sum(a)==r[key],message)
    if r['reference']:
        a=r['accuracy']
        require(all(math.isfinite(v) and v>=0 for v in a.values()),message)
        require(a['uv_sign_mismatches']==0 and a['s_mean']<=a['s_max'] and a['u_mean']<=a['u_max'],message)
        require(max(a[k] for k in ('s_max','u_orth','v_orth','reconstruction'))<1e-3,message)
    require(not any(k.endswith('_ms') for k in r),message)


def table(rows):
    f=io.StringIO()
    writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return f.getvalue().encode()


def fmt(x):
    return format(x,'.9g')


def reports(rows,history):
    with gzip.open(history,'rt') as f:
        previous={int(r['source_row']['case_id']):r for r in map(json.loads,f)}
    source=hashlib.sha256((HERE/'experiment.py').read_bytes()).hexdigest()
    require(len({(r['solver_sha256'],r['generator_sha256']) for r in rows})==1,
            'mixed work study libraries or generators')
    cases=defaultdict(dict)
    for r in rows:
        i,name=r['case_id'],r['variant']
        verify(r,previous[i],source)
        require(name not in cases[i],'duplicate work study case')
        cases[i][name]=r
    counts=[]
    groups=defaultdict(list)
    for i,plans in sorted(cases.items()):
        base=plans['base']
        n=base['n']
        aspect='square' if base['m']==n else 'tall'
        for name,r in sorted(plans.items()):
            require(r['reference']==base['reference'],'mixed reference modes')
            a=r.get('accuracy',{})
            line={k:r[k] for k in ('case_id','m','n','cond_exp','variant','sort','seed_policy',
                                   'finish_policy','steps','previous_sweeps',*COUNTS)}
            line['gram_blocks_after_reuse']=4*r['gram']-3*r['diagonal_hits']
            line['peak_core_grams']=max(r['gram_by_core'])
            line['peak_core_updates']=max(r['b_updates_by_core'])
            line.update({k:fmt(a[k]) if k in a else '' for k in ERRORS})
            counts.append(line)
            groups[(aspect,n,name)].append((r,base))
    pairs=[]
    for (aspect,n,name),both in sorted(groups.items()):
        # Every relative change is paired by case, including when only a subset
        # supports a QR-derived seed. No weighting by host or device runtime.
        row=dict(shape=aspect,n=n,variant=name,cases=len(both))
        for key in COUNTS:
            total=sum(r[key] for r,b in both)
            orig=sum(b[key] for r,b in both)
            row[key]=total
            row[key+'_delta_pct']=round(100*(total/orig-1),4) if orig else ''
        row['fewer_updates']=sum(r['b_updates']<b['b_updates'] for r,b in both)
        row['more_updates']=sum(r['b_updates']>b['b_updates'] for r,b in both)
        row['median_sweep_difference_vs_device']=median(r['sweeps']-r['previous_sweeps'] for r,b in both)
        refs=[r['accuracy'] for r,b in both if r['reference']]
        row['references']=len(refs)
        for k in ('s_max','u_max','reconstruction','u_orth','v_orth'):
            row['worst_'+k]=fmt(max(t[k] for t in refs)) if refs else ''
        pairs.append(row)
    return {'cases.csv':table(counts),'groups.csv':table(pairs)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'evidence/aspect/work')
    p.add_argument('--history',type=Path,default=ROOT/'evidence/balance/full/trials.jsonl.gz')
    p.add_argument('--raw',type=Path,help='archive JSON files from experiment.py')
    a=p.parse_args()
    path=a.out/'work.jsonl.gz'
    if a.raw:
        rows=[json.loads(f.read_text()) for f in sorted(a.raw.glob('*.json'))]
    else:
        with gzip.open(path,'rt') as f:
            rows=list(map(json.loads,f))
    tables=reports(rows,a.history)
    if a.raw:
        a.out.mkdir(parents=True,exist_ok=True)
        text=''.join(json.dumps(r,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n' for r in rows)
        path.write_bytes(gzip.compress(text.encode(),mtime=0))
    for name,data in tables.items():
        dest=a.out/name
        if a.raw:
            dest.write_bytes(data)
        require(dest.read_bytes()==data,'out of date '+name)
        print(name,len(data.splitlines())-1,'verified')


if __name__=='__main__':
    main()
