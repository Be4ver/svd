#!/usr/bin/env python3
"""Replay per-pair CPU counts on two legal schedules and verify the per-sweep archive."""
import argparse
from collections import defaultdict
import ctypes as ct
import gzip
import hashlib
import json
from pathlib import Path
from report import ROOT,require,table

METRICS=('slots','gram','b_updates','rounds','pivots')
TRIALS=('anti','p4d16')


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def records(path):
    with gzip.open(path,'rt') as stream:
        return list(map(json.loads,stream))


def replay(library,raw,inputs):
    import numpy as np
    lib=ct.CDLL(str(library.resolve()))
    run=lib.queue_replay
    array=lambda kind:np.ctypeslib.ndpointer(dtype=kind,flags='C_CONTIGUOUS')
    run.argtypes=[ct.c_int]*4+[array('u2'),array('i2'),array('i8')]
    run.restype=ct.c_int
    rows=[]
    for key in sorted(inputs):
        for variant in TRIALS:
            log=raw/f'{key}_{variant}.npz'
            entry=json.loads(log.with_suffix('.json').read_text())
            require(digest(log)==entry['queue_sha'] and key==entry['case_id']
                    and variant==entry['variant'],'wrong trace '+str(log))
            with np.load(log,allow_pickle=False) as data:
                full,prefix,trace=data['complete'],data['prefix'],data['log']
                h=entry['n']//64
                passes=4 if variant=='p4d16' else 0
                require(int(data['block'])==32 and int(data['n'])==entry['n'] and
                        int(data['anti'])==1 and int(data['passes'])==passes and
                        data['hist'].tolist()==entry['active_history'],'mismatched trace metadata')
            require(full.shape==(2*h-1,h,2) and trace.ndim==3 and trace.shape[1:]==(h,2)
                    and prefix.shape==(2*(2*h//16) if passes else 0,h,2),'invalid trace dimensions')
            entry['sweep_counts']=[]
            epoch=0
            for s in range(entry['sweeps']):
                compact=s<passes
                pairs=prefix if compact else full
                work=trace[epoch:epoch+len(pairs)]
                require(work.shape==pairs.shape,'missing trace rows')
                out=np.zeros((5,len(METRICS)),'i8')
                code=run(h*2,len(pairs),epoch,compact,pairs,work,out)
                if code:
                    raise RuntimeError(f'replay failed {key} {variant} sweep {s} status {code}')
                epoch+=len(pairs)
                entry['sweep_counts'].append(out.tolist())
            require(len(trace)==epoch,'extra trace rows')
            entry['replay_sha256']=digest(library)
            rows.append(entry)
    return rows


def summarize(entries,history):
    inputs={int(r['source_row']['case_id']):r for r in history
            if r['source_row']['m']==r['source_row']['n'] and int(r['source_row']['n'])>=2112
            and int(r['source_row']['cond_exp']) in (2,8)}
    expected={(k,v) for k in inputs for v in TRIALS}
    cases=[]
    for r in entries:
        key=r['case_id']
        variant=r['variant']
        require((key,variant) in expected,'duplicate or unexpected trace')
        expected.remove((key,variant))
        p=inputs[key]
        h=r['n']//64
        passes=4 if variant=='p4d16' else 0
        require(r['input_sha256']==p['input_sha256'] and r['case']==p['case'] and
                all(r[k]==int(p['source_row'][k]) for k in ('m','n','seed','cond_exp')) and
                r['scope']=='cpu_work_only' and r['finish_block']==p['finish_block']==32 and
                r['seed_policy']==r['finish_policy']=='anti' and not r['sort'] and
                r['steps']==4 and 33<=h<=125 and h%2==1 and h*64==r['n'],'inconsistent queue input')
        require(r['converged'] and r['active_history'][-1]==0 and
                len(r['sweep_counts'])==r['sweeps']==len(r['active_history'])>passes,'invalid convergence')
        totals=[[0]*5 for _ in range(5)]
        for s,counts in enumerate(r['sweep_counts']):
            require(len(counts)==5 and all(len(z)==5 and
                    all(type(v) is int and v>=0 for v in z) for z in counts),'invalid counters')
            total,before,after,old,new=counts
            rounds=2*(2*h//16) if s<passes else 2*h-1
            require(total[0]==h*rounds and before[0]==after[0]==(total[0]+19)//20
                    and total[2]==r['active_history'][s] and total[0]>=total[1]>=total[2]
                    and total[4]>=total[3]>=total[2],'invalid queue totals')
            if h<60 or s<passes:
                require(before==after and old==new,'mapping changed outside its valid range')
            for i,z in enumerate(counts):
                for j,v in enumerate(z):
                    divisor=20 if i in (1,2) else 40
                    require(v<=total[j]<=divisor*v,'inconsistent per-core or chain count')
                    totals[i][j]+=v
        require(all(r[k]==totals[0][j] for j,k in enumerate(METRICS) if j),'work differs')
        item=dict(case_id=key,n=r['n'],cond_exp=r['cond_exp'],variant=variant,enabled=h>=60,
                  sweeps=r['sweeps'])
        for j,keyname in enumerate(METRICS):
            for i,prefix in enumerate(('total','peak_before','peak_after','chain_before','chain_after')):
                item[keyname+'_'+prefix]=totals[i][j]
        cases.append(item)
    require(not expected,'missing paired queue trials')
    by=defaultdict(list)
    for item in cases:
        by[item['enabled'],item['variant'],item['cond_exp']].append(item)
    groups=[]
    for (enabled,variant,e),rows in sorted(by.items()):
        g=dict(enabled=enabled,variant=variant,cond_exp=e,cases=len(rows))
        for k in METRICS:
            for metric in ('peak','chain'):
                name=k+'_'+metric
                a,b=name+'_before',name+'_after'
                g[name+'_pct']=round(100*(sum(r[b] for r in rows)/sum(r[a] for r in rows)-1),4)
                g[name+'_improved']=sum(r[b]<r[a] for r in rows)
                g[name+'_regressed']=sum(r[b]>r[a] for r in rows)
        groups.append(g)
    return {'queue_cases.csv':table(cases),'queue_groups.csv':table(groups)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',type=Path)
    p.add_argument('--library',type=Path)
    p.add_argument('--history',type=Path,default=ROOT/'evidence/balance/full/trials.jsonl.gz')
    p.add_argument('--out',type=Path,default=ROOT/'evidence/aspect/work')
    a=p.parse_args()
    if bool(a.raw)!=bool(a.library):
        p.error('provide both --raw and --library when importing')
    history=records(a.history)
    target=a.out/'queue.jsonl.gz'
    if a.raw:
        ids=[int(x['source_row']['case_id']) for x in history if x['source_row']['m']==x['source_row']['n']
             and int(x['source_row']['n'])>=2112 and int(x['source_row']['cond_exp']) in (2,8)]
        rows=replay(a.library,a.raw,ids)
    else:
        rows=records(target)
    tables=summarize(rows,history)
    if a.raw:
        a.out.mkdir(exist_ok=True,parents=True)
        content=''.join(json.dumps(r,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n' for r in rows)
        target.write_bytes(gzip.compress(content.encode(),mtime=0))
    for name,data in tables.items():
        path=a.out/name
        if a.raw:
            path.write_bytes(data)
        require(path.read_bytes()==data,'stale '+name)
        print(name,len(data.splitlines())-1,'verified')


if __name__=='__main__':
    main()
