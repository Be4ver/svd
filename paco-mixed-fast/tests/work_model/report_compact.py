#!/usr/bin/env python3
"""Verify per-sweep candidate counts and matched CPU controls for compact bands."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path
import re

from report import HERE, ROOT, ERRORS, COUNTS, require, fmt, table


def read(path):
    with gzip.open(path,'rt') as f:
        return list(map(json.loads,f))


def digest(name):
    return hashlib.sha256((HERE/name).read_bytes()).hexdigest()


def summarize(rows,history,prior):
    inputs={int(r['source_row']['case_id']):r for r in read(history)}
    before={(r['case_id'],r['variant']):r for r in read(prior)}
    script,layout,base=map(digest,('compact_trial.py','compact_layout.cpp','experiment.py'))
    data=defaultdict(dict)
    require(len({r['solver_sha256'] for r in rows})==1,'mixed CPU solver binaries')
    for r in rows:
        i,name=r['case_id'],r['variant']
        msg=f'invalid compact study {i} {name}'
        m,n=r['m'],r['n']
        p=inputs[i]
        require(p['input_sha256']==r['input_sha256'] and p['case']==r['case'] and
                all(int(p['source_row'][k])==r[k] for k in ('m','n','cond_exp','seed')) and
                all(p[k]==r[k] for k in ('seed_block','finish_block')),msg)
        require(name not in data[i] and r['scope']=='cpu_work_only' and
                (r['source_sha256'],r['compact_source'],r['layout_source'])==(base,script,layout)
                and not any(k.endswith('_ms') for k in r),msg)
        match=re.fullmatch(r'(extra_|qr_|finish_)?(?:anti|p([246])d(8|16|32))',name)
        require(match,msg)
        extra=match[1]=='extra_'
        seed='qr' if match[1]=='qr_' else 'circle' if match[1]=='finish_' else 'anti'
        if seed=='circle':
            require(r['finish_source']==digest('finish_trial.py'),msg)
        steps=(1 if n<512 else 3 if n<2048 or n>=8192 else 4)+int(extra)
        require(not r['sort'] and r['steps']==steps and r['seed_policy']==seed
                and r['finish_policy']=='anti' and (seed!='qr' or m>n),msg)
        b=r['finish_block']
        nb=2*((n+2*b-1)//(2*b))
        passes=int(match[2] or 0)
        w=max(1,nb//int(match[3])) if passes else 0
        full=nb*(nb-1)//2
        h=r['active_history']
        require(4<=nb<=256 and 2*w<nb and passes==r['passes'] and w==r['radius'] and
                r['converged'] and h[-1]==0 and passes<len(h)==r['sweeps']<=40,msg)
        pad=passes*w*(w+1)//2
        slots=nb*w*passes+full*(len(h)-passes)
        require(r['slots']==slots and r['padding']==pad and full<=r['gram']<=slots-pad and
                all(0<=v<=nb*w-w*(w+1)//2 for v in h[:passes]) and
                all(0<v<=full for v in h[passes:-1]) and
                sum(h)==r['b_updates']<=r['gram'] and
                r['b_updates']<=r['rounds']<=r['pivots']<=b*r['rounds'],msg)
        for key in COUNTS[1:]:
            a=r[key+'_by_core']
            require(len(a)==20 and all(type(v) is int and v>=0 for v in a) and sum(a)==r[key],msg)
        require(r['diagonal_hits']<=r['gram'] and
                (not r['diagonal_hits'] or (n>=1024 and b in (32,64))),msg)
        e=r['accuracy']
        require(r['reference'] and all(math.isfinite(v) and v>=0 for v in e.values()) and
                e['uv_sign_mismatches']==0 and e['s_mean']<=e['s_max'] and e['u_mean']<=e['u_max']
                and max(e[k] for k in ('s_max','u_orth','v_orth','reconstruction'))<1e-3,msg)
        old=before.get((i,'anti_extra' if extra else 'finish_only' if seed=='circle' else name))
        if old and not passes:
            # Slot rotation may change the owner but keeps every row pair.
            require(all(r[k]==old[k] for k in (*COUNTS,'active_history','accuracy','generator_sha256')),msg)
        data[i][name]=r
    cases=[]
    by_shape=defaultdict(list)
    for i,tests in sorted(data.items()):
        for name,r in sorted(tests.items()):
            prefix=next((p for p in ('extra_','qr_','finish_') if name.startswith(p)), '')
            ctrl=tests[prefix+'anti']
            ref=tests['anti']
            metrics=dict(case_id=i,m=r['m'],n=r['n'],cond_exp=r['cond_exp'],variant=name,
                         steps=r['steps'],passes=r['passes'],radius=r['radius'],padding=r['padding'])
            for key in ('slots',*COUNTS):
                metrics[key]=r[key]
                metrics[key+'_control']=ctrl[key]
                metrics[key+'_initial']=ref[key]
            for k in ('b_updates','gram'):
                metrics['peak_'+k]=max(r[k+'_by_core'])
            metrics.update({k:fmt(r['accuracy'][k]) for k in ERRORS})
            cases.append(metrics)
            by_shape[(r['m']==r['n'],r['n'],name)].append(metrics)
    groups=[]
    for (square,n,variant),rows in sorted(by_shape.items()):
        row=dict(shape='square' if square else 'tall',n=n,variant=variant,cases=len(rows))
        for key in ('slots','sweeps','gram','b_updates','pivots','rounds'):
            total=sum(m[key] for m in rows)
            for control in ('control','initial'):
                old=sum(m[key+'_'+control] for m in rows)
                row[key+'_vs_'+control+'_pct']=round(100*(total/old-1),4) if old else ''
        row['fewer_updates']=sum(z['b_updates']<z['b_updates_control'] for z in rows)
        row['more_updates']=sum(z['b_updates']>z['b_updates_control'] for z in rows)
        for key in ('s_max','u_max','v_max','reconstruction','u_orth','v_orth'):
            row['worst_'+key]=fmt(max(float(m[key]) for m in rows))
        groups.append(row)
    return {'compact_cases.csv':table(cases),'compact_groups.csv':table(groups)}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',type=Path)
    p.add_argument('--history',type=Path,default=ROOT/'evidence/balance/full/trials.jsonl.gz')
    p.add_argument('--out',type=Path,default=ROOT/'evidence/aspect/work')
    a=p.parse_args()
    dest=a.out/'compact.jsonl.gz'
    rows=[json.loads(f.read_text()) for f in sorted(a.raw.glob('*.json'))] if a.raw else read(dest)
    tables=summarize(rows,a.history,a.out/'work.jsonl.gz')
    if a.raw:
        text=''.join(json.dumps(r,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n' for r in rows)
        dest.write_bytes(gzip.compress(text.encode(),mtime=0))
    for name,content in tables.items():
        path=a.out/name
        if a.raw:
            path.write_bytes(content)
        require(path.read_bytes()==content,'out of date '+name)
        print(name,len(content.splitlines())-1,'verified')
