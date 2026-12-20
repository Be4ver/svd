#!/usr/bin/env python3
"""Check the archived 8000x8000 counters and bound reusable Gram work, without timing predictions."""
import argparse
import csv
import gzip
import io
import json
import math
from pathlib import Path
from statistics import median

ROOT=Path(__file__).resolve().parents[1]


def hits(candidates,grams,updates,pairs,sweep):
    """Closed interval for the number of XY-only products in a fixed sweep trace."""
    if not (pairs>0 and candidates==(2*pairs-1)*pairs and 0<=updates<=grams<=candidates):
        raise ValueError('invalid block counters')
    if sweep==1:
        return 0,0
    # There are up to pairs full jobs in round zero. Every update can
    # invalidate at most two jobs in the following round.
    low=max(0, grams-pairs-2*updates)
    # All but the last round's updates force at least one fresh pair per
    # update in the next round. The same blocks cannot be skipped then.
    first=max(0, grams-(candidates-pairs))
    high=grams-first-max(0,updates-pairs)
    if not 0<=low<=high<=grams:
        raise ValueError('inconsistent interval')
    return low,high


def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def check(root):
    directory=root/'evidence/aspect/history8000'
    cases=read(directory/'cases.csv')
    sweeps=read(directory/'sweeps.csv')
    fixed=read(directory/'fixed_basis.csv')
    with gzip.open(root/'evidence/balance/full/trials.jsonl.gz','rt') as f:
        trials={int(r['source_row']['case_id']):r for r in map(json.loads,f)
                if int(r['source_row']['case_id']) in range(2108,2112)}
    if (len(cases)!=4 or len(fixed)!=4 or len(trials)!=4 or
            sum(int(r['fp32_sweeps']) for r in cases)!=len(sweeps)):
        raise ValueError('incomplete 8000 trace')
    out=io.StringIO()
    table=None
    for case_id,row,diag in zip(range(2108,2112),cases,fixed):
        trial=trials[case_id]
        target=int(row['kappa_target'])
        if (case_id!=int(row['case_id']) or int(row['seed'])!=int(trial['source_row']['seed'])
                or row['input_sha256']!=trial['input_sha256'] or trial['finish_block']!=32
                or float(trial['source_row']['cond'])!=target or int(diag['kappa_target'])!=target
                or int(diag['seed'])!=2108 or (case_id==2108)!=(row['input_sha256']==diag['input_sha256'])):
            raise ValueError('input identity or short-side block changed')
        gap=100*(1-target**(-1/7999))
        if not math.isclose(float(row['relative_gap_pct']),gap,abs_tol=6e-8):
            raise ValueError('incorrect relative gap')
        for mode in ('withU','noU'):
            measured=next(t for t in trial[mode] if t['variant']=='candidate')
            if (median(measured['ms'][1:])!=float(row[mode+'_total_ms']) or
                    median(measured['finish_ms'][1:])!=float(row[mode+'_fp32_ms']) or
                    measured['sweeps'][1]!=int(row['fp32_sweeps'])):
                raise ValueError('archived time or sweep count mismatch')
        trace=[s for s in sweeps if int(s['case_id'])==case_id]
        if [int(s['sweep']) for s in trace]!=list(range(1,int(row['fp32_sweeps'])+1)):
            raise ValueError('nonconsecutive sweeps')
        lo=hi=grams=updates=0
        for s in trace:
            n,g,a=[int(s[k]) for k in ('candidate_pairs','gram_calls','block_updates')]
            if (g+int(s['cached_pairs'])!=n or g-a!=int(s['gram_no_update']) or
                    int(s['noU_q_updates']) or int(s['withU_q_updates'])!=a):
                raise ValueError('inconsistent application counts')
            lower,upper=hits(n,g,a,125,int(s['sweep']))
            lo+=lower
            hi+=upper
            grams+=g
            updates+=a
        if (grams,updates)!=(int(row['fp32_gram_calls']),int(row['block_updates'])):
            raise ValueError('inconsistent Gram counts')
        # A full Gram costs four b-by-b products. A cache hit costs one.
        entry=dict(case_id=case_id,kappa=target,grams=grams,updates=updates,
                   cross_only_min=lo,cross_only_max=hi,
                   gram_mmad_saved_min_pct=round(75*lo/grams,4),
                   gram_mmad_saved_max_pct=round(75*hi/grams,4))
        if table is None:
            table=csv.DictWriter(out,fieldnames=list(entry),lineterminator='\n')
            table.writeheader()
        table.writerow(entry)
    return out.getvalue().encode()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--write',action='store_true')
    a=p.parse_args()
    dest=ROOT/'evidence/aspect/history8000/gram_work_bounds.csv'
    result=check(ROOT)
    if a.write:
        dest.write_bytes(result)
    if result!=dest.read_bytes():
        raise ValueError('Gram work interval summary differs')
    print(result.decode(),end='')
