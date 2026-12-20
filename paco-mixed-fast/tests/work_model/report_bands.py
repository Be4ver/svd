#!/usr/bin/env python3
"""Pair restricted starts with the same complete antidiagonal schedule on CPU."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path
import re

from report import HERE, ROOT, ERRORS, COUNTS, require, fmt, table


def summarize(rows, prior):
    sources=hashlib.sha256((HERE/'band_trial.py').read_bytes()).hexdigest()
    with gzip.open(prior,'rt') as stream:
        base={p['case_id']:p for p in map(json.loads,stream) if p['variant']=='anti'}
    by_case=defaultdict(dict)
    for r in rows:
        i,method=r['case_id'],r['variant']
        why=f'invalid band trial {i} {method}'
        require(method not in by_case[i],why)
        b=base[i]
        require(all(r[k]==b[k] for k in (
            'case','m','n','cond_exp','scope','seed_block','finish_block','steps','seed_policy','sort',
            'input_sha256','solver_sha256','generator_sha256')),why)
        require(r['reference'] and r['scope']=='cpu_work_only' and r['converged']
                and r['seed_policy']=='anti' and int(r['seed'])==b['seed']
                and r['source_sha256']==sources and r['base_sha256']==b['source_sha256']
                and not any(key.endswith('_ms') for key in r),why)
        if method=='anti':
            require(all(r[k]==b[k] for k in (*COUNTS,'active_history','accuracy')),why)
        else:
            require(re.fullmatch(r'[246]-(?:2|4|8|16)-0|[35]-2-0|4-[48]-1',method),why)
            sweeps,den,start=map(int,method.split('-'))
            require(r['sweeps']>sweeps+start and r['finish_policy']==method,why)
        nb=2*((r['n']+2*r['finish_block']-1)//(2*r['finish_block']))
        total=nb*(nb-1)//2
        h=r['active_history']
        require(h[-1]==0 and len(h)==r['sweeps']<=40 and all(0<=v<=total for v in h)
                and sum(h)==r['b_updates']<=r['gram']<=total*r['sweeps']
                and total<=r['gram'] and r['b_updates']<=r['rounds']<=r['pivots'],why)
        for key in COUNTS[1:]:
            v=r[key+'_by_core']
            require(len(v)==20 and all(type(t) is int and t>=0 for t in v) and sum(v)==r[key],why)
        e=r['accuracy']
        require(all(math.isfinite(t) and t>=0 for t in e.values()) and e['uv_sign_mismatches']==0
                and max(e[k] for k in ('s_max','reconstruction','u_orth','v_orth'))<1e-3,why)
        by_case[i][method]=r
    per_case=[]
    by_method=defaultdict(list)
    for i,trial in sorted(by_case.items()):
        control=trial['anti']
        for method,r in sorted(trial.items()):
            if method=='anti':
                continue
            steps,den,first=map(int,method.split('-'))
            nb=2*((r['n']+2*r['finish_block']-1)//(2*r['finish_block']))
            # The device forces a visit to round 0 upon reopening the band.
            # Our count model reuses unchanged checks there. At most one
            # matching (nb/2 Gram calls) differs. No new pivot is possible
            # on an unchanged, already tested pair at the same tolerance.
            record=dict(case_id=i,m=r['m'],n=r['n'],cond_exp=r['cond_exp'],variant=method,
                        start=first,passes=steps,radius=max(1,nb//den),
                        full_passes=r['sweeps']-steps,transition_gram_bound=nb//2)
            for key in ('sweeps','gram','b_updates','rounds','pivots'):
                record[key+'_control']=control[key]
                record[key]=r[key]
            record.update({k:fmt(r['accuracy'][k]) for k in ERRORS})
            per_case.append(record)
            by_method[(r['m']==r['n'],r['n'],method)].append(record)
    groups=[]
    for (square,n,method),records in sorted(by_method.items()):
        row=dict(shape='square' if square else 'tall',n=n,variant=method,cases=len(records))
        for key in ('sweeps','gram','b_updates','rounds','pivots'):
            new=sum(z[key] for z in records)
            old=sum(z[key+'_control'] for z in records)
            row[key+'_delta_pct']=round(100*(new/old-1),4)
            if key=='gram':
                upper=new+sum(z['transition_gram_bound'] for z in records)
                row['gram_delta_upper_pct']=round(100*(upper/old-1),4)
        row['fewer_updates']=sum(z['b_updates']<z['b_updates_control'] for z in records)
        row['more_updates']=sum(z['b_updates']>z['b_updates_control'] for z in records)
        for k in ('s_max','u_max','reconstruction','u_orth','v_orth'):
            row['worst_'+k]=fmt(max(float(z[k]) for z in records))
        groups.append(row)
    require(groups,'empty trial collection')
    return {'band_cases.csv':table(per_case),'band_groups.csv':table(groups)}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',type=Path,help='directory of CPU trial records')
    p.add_argument('--out',type=Path,default=ROOT/'evidence/aspect/work')
    a=p.parse_args()
    target=a.out/'bands.jsonl.gz'
    if a.raw:
        rows=[json.loads(f.read_text()) for f in sorted(a.raw.glob('*.json'))]
    else:
        with gzip.open(target,'rt') as stream:
            rows=list(map(json.loads,stream))
    tables=summarize(rows,a.out/'work.jsonl.gz')
    if a.raw:
        text=''.join(json.dumps(r,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n' for r in rows)
        target.write_bytes(gzip.compress(text.encode(),mtime=0))
    for name,data in tables.items():
        path=a.out/name
        if a.raw:
            path.write_bytes(data)
        require(path.read_bytes()==data,'out of date '+name)
        print(name,len(data.splitlines())-1,'verified')
