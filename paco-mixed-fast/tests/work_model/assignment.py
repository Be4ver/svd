#!/usr/bin/env python3
"""Verify that rotating physical slots preserves every modeled operation."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path

from report import ROOT, COUNTS, table, verify, HERE
import hashlib


def compare(rows, before, history):
    with gzip.open(before/'work.jsonl.gz','rt') as f:
        original={(r['case_id'],r['variant']):r for r in map(json.loads,f)}
    with gzip.open(history,'rt') as f:
        prior={int(r['source_row']['case_id']):r for r in map(json.loads,f)}
    source=hashlib.sha256((HERE/'experiment.py').read_bytes()).hexdigest()
    records=[]
    sums=defaultdict(list)
    for record in rows:
        i,variant=record['case_id'],record['variant']
        reference=original[i,variant]
        verify(record,prior[i],source)
        if record['solver_sha256']==reference['solver_sha256']:
            raise ValueError('expected an independent build with rotating slots')
        for k in set(reference)|set(record):
            if k!='solver_sha256' and not k.endswith('_by_core') and record[k]!=reference[k]:
                raise ValueError(f'changed work, convergence or accuracy on {i} {variant} {k}')
        n=record['n']
        jobs=(n+2*record['finish_block']-1)//(2*record['finish_block'])
        rotated=jobs<=32 and bool(jobs&(jobs-1))
        line=dict(case_id=i,n=n,variant=variant,jobs=jobs,rotated=rotated)
        for key in COUNTS[1:]:
            name=key+'_by_core'
            if not rotated and record[name]!=reference[name]:
                raise ValueError('changed the assignment for a control')
            line['before_peak_'+key]=max(reference[name])
            line['after_peak_'+key]=max(record[name])
        records.append(line)
        sums[n,variant].append(line)
    if len({(r['case_id'],r['variant']) for r in records})!=len(records):
        raise ValueError('duplicate comparison')
    groups=[]
    for (n,variant),group in sorted(sums.items()):
        row=dict(n=n,variant=variant,cases=len(group),rotated=group[0]['rotated'])
        for key in COUNTS[1:]:
            x=[r['before_peak_'+key] for r in group]
            y=[r['after_peak_'+key] for r in group]
            row[key+'_peak_before']=sum(x)
            row[key+'_peak_after']=sum(y)
            row[key+'_peak_delta_pct']=round(100*(sum(y)/sum(x)-1),4) if sum(x) else ''
            row[key+'_peak_improved']=sum(a>b for a,b in zip(x,y))
            row[key+'_peak_regressed']=sum(a<b for a,b in zip(x,y))
        groups.append(row)
    return {'slot_cases.csv':table(records),'slot_groups.csv':table(groups)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'evidence/aspect/work')
    p.add_argument('--history',type=Path,default=ROOT/'evidence/balance/full/trials.jsonl.gz')
    p.add_argument('--raw',type=Path,help='JSON directory modeled with SVD_ROTATE_PAIR_SLOTS=1')
    a=p.parse_args()
    path=a.out/'rotated.jsonl.gz'
    if a.raw:
        rows=[json.loads(f.read_text()) for f in sorted(a.raw.glob('*.json'))]
    else:
        with gzip.open(path,'rt') as f:
            rows=list(map(json.loads,f))
    tables=compare(rows,a.out,a.history)
    if a.raw:
        lines=''.join(json.dumps(r,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n' for r in rows)
        path.write_bytes(gzip.compress(lines.encode(),mtime=0))
    for name,content in tables.items():
        dest=a.out/name
        if a.raw:
            dest.write_bytes(content)
        if dest.read_bytes()!=content:
            raise ValueError('out of date '+name)
        print(name,len(content.splitlines())-1,'verified')


if __name__=='__main__':
    main()
