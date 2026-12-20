#!/usr/bin/env python3
"""Audit device medians and summarize matched condition-number groups in either run format."""
import argparse
from collections import defaultdict
import csv
import gzip
import json
import math
from pathlib import Path
from statistics import geometric_mean, median

from benchmark_balance import sha
from benchmark_aspect import panel_decisions


def require(ok, message):
    if not ok:
        raise ValueError(message)


def records(run, legacy, history=None):
    """Recompute medians from raw repetitions. First repetition is always warmup."""
    with (run/'gpu_vs_npu.csv').open(encoding='utf-8-sig',newline='') as f:
        table=list(csv.DictReader(f))
    by_id={t['case_id']:t for t in table}
    require(len(table)==len(by_id)>0,'empty table or repeated case ID')
    seen=set()
    with gzip.open(run/'trials.jsonl.gz','rt',encoding='utf-8') as f:
        for line in f:
            raw=json.loads(line)
            source=raw['source_row']
            i=source['case_id']
            require(i not in seen and i in by_id and source['batch']=='1','unexpected case '+i)
            seen.add(i)
            row=by_id[i]
            m,n,e=map(int,[source['m'],source['n'],source['cond_exp']])
            fixed='diagnostic_seed' in source
            require(all(row[k]==source[k] for k in ('m','n','cond','cond_exp','batch','seed')),'row mismatch '+i)
            require(len(raw['input_sha256'])==64,'missing input hash')
            if history:
                require(not fixed and raw['input_sha256']==history[i]['digest'],'changed input '+i)
            if legacy:
                items={'mixed':{mode:next(t for t in raw[mode] if t['variant']=='candidate')
                                for mode in ('withU','noU')}}
            else:
                items=raw['variants']
            for name,modes in items.items():
                for mode,t in modes.items():
                    if legacy:
                        ms=t['ms']
                        high=median(t['finish_ms'][1:])
                        sweeps=t['sweeps'][1]
                        accuracy={}
                    else:
                        meta=t['metrics']
                        require(meta['converged'] and meta['precision']=='mixed' and meta['accurate_tail']
                                and meta.get('qr_preprocess',True) and not meta.get('fixed_sweeps',False),
                                'solver contract mismatch '+i)
                        require(math.isclose(meta['tolerance'],2.5*2**-23,rel_tol=1e-7),'unexpected tolerance')
                        reps=meta['runs']
                        choices=panel_decisions(meta)
                        if 'tall_qr' in meta:
                            require(int(row[name+'_'+mode+'_guarded_qr_status'])==choices[0],
                                    'guarded panel decision differs from CSV '+i)
                        require(all(r['stage3_converged'] for r in reps),'unconverged repetition')
                        ms=[r['total_stream_ms'] for r in reps]
                        high=(median(r['stage3_fp32_ms'] for r in reps[1:])
                              if 'stage3_fp32_ms' in reps[0] else None)
                        sweeps=reps[0]['stage3_sweeps']
                        require(all(r['stage3_sweeps']==sweeps for r in reps),'inconsistent repeat')
                        accuracy=t['accuracy']
                        require(all(math.isfinite(v) and v>=0 for v in accuracy.values()),
                                'invalid accuracy record '+i)
                        require(not accuracy.get('uv_sign_mismatches',0),'inconsistent U/V signs '+i)
                        require(all(float(row[name+'_'+mode+'_'+k])==v for k,v in accuracy.items()),
                                'reference metrics differ from CSV '+i)
                        if mode=='withU':
                            require(0<=accuracy['probe_residual']<=5e-5,'large probe residual')
                    require(len(ms)>=2 and all(math.isfinite(x) and x>0 for x in ms),'invalid device time '+i)
                    t50=median(ms[1:])
                    prefix=name+'_'+mode
                    require(math.isclose(float(row['npu_'+prefix+'_ms']),t50,rel_tol=1e-9),'time mismatch '+i)
                    if not legacy:
                        require(t50==t['device_ms'] and int(row[prefix+'_samples'])==len(ms)-1,
                                'sample count or median mismatch '+i)
                    speed=None
                    if mode in ('withU','noU') and not fixed:
                        gpu=float(source['time_'+mode+'_ms'])
                        speed=gpu/t50
                        require(math.isfinite(gpu) and gpu>0 and
                                math.isclose(speed,float(row['speedup_'+prefix]),rel_tol=1e-9),
                                'speedup mismatch '+i)
                    else:
                        require(not row.get('speedup_'+prefix),'mismatched GPU time '+i)
                    before=None
                    if history and mode in ('withU','noU'):
                        before=history[i][mode]/t50
                        if row.get('previous_over_'+prefix):
                            require(math.isclose(float(row['previous_over_'+prefix]),before,rel_tol=1e-9),
                                    'previous result mismatch '+i)
                    yield dict(variant=name,mode=mode,id=int(i),m=m,n=n,e=e,t=t50,high=high,
                               speed=speed,before=before,sweeps=sweeps,accuracy=accuracy,
                               digest=raw['input_sha256'])
    require(seen==by_id.keys(),'trial and table coverage differ')


def families(m,n):
    yield 'all'
    yield 'square' if m==n else 'rectangular'
    if n<=32 and m==n: yield 'small_square'
    if n==64 and m>n: yield 'tall_64'
    if n==320 and m>n: yield 'tall_320'
    if m>=2*n: yield 'aspect_ge2'
    if m>=4*n: yield 'aspect_ge4'
    if m>=8*n: yield 'aspect_ge8'
    if n>=2048: yield 'n_ge2048'
    if m==8000: yield 'm8000'
    if m==n==8000: yield 'square8000'


def time_groups(samples):
    groups=defaultdict(list)
    for r in samples:
        for kind in families(r['m'],r['n']):
            for exponent in ('all',str(r['e'])):
                groups[r['variant'],r['mode'],kind,exponent].append(r)
    for (label,mode,family,e),tests in sorted(groups.items()):
        x=dict(variant=label,mode=mode,family=family,cond_exp=e,cases=len(tests),
               median_ms=median(t['t'] for t in tests),median_sweeps=median(t['sweeps'] for t in tests))
        for metric,name in (('speed','gpu'),('before','previous')):
            values=[t[metric] for t in tests if t[metric] is not None]
            if not values:
                continue
            require(len(values)==len(tests),'mixed timing populations')
            x['npu_wins_over_'+name]=sum(z>1 for z in values)
            x['npu_above_2x_'+name]=sum(z>2 for z in values)
            x['speedup_vs_'+name+'_min']=min(values)
            x['speedup_vs_'+name+'_median']=median(values)
            x['speedup_vs_'+name+'_geomean']=geometric_mean(values)
            x['speedup_vs_'+name+'_worst_id']=min(tests,key=lambda t:t[metric])['id']
        x['reference_cases']=sum('s_max' in t['accuracy'] for t in tests)
        for key in ('s_mean','s_max','u_mean','u_max','v_mean','v_max','u_orth','v_orth',
                    'reconstruction','probe_residual','av_tail_max','atu_tail_max','av_tail_norm_a',
                    'atu_tail_norm_a','rounded_ref_av_tail_max','rounded_ref_atu_tail_max'):
            err=[float(t['accuracy'][key]) for t in tests if key in t['accuracy']]
            if err: x['worst_'+key]=max(err)
        yield x


def condition_groups(samples):
    groups=defaultdict(dict)
    for row in samples:
        size=(row['m'],row['n'])
        key=(row['variant'],row['mode'],*size)
        require(row['e'] not in groups[key],'multiple seeds for a single condition and shape')
        groups[key][row['e']]=row
    summaries=defaultdict(list)
    for (name,mode,m,n),group in sorted(groups.items()):
        if any(k not in group for k in (2,4,6,8)): continue
        ordered=[group[k] for k in (2,4,6,8)]
        for family in families(m,n):
            summaries[name,mode,family].append(ordered)
    for (name,mode,family),cases in sorted(summaries.items()):
        item=dict(variant=name,mode=mode,family=family,shapes=len(cases))
        for field in ('t','high','sweeps'):
            pairs=[[r[field] for r in test] for test in cases if all(r[field] is not None for r in test)]
            if not pairs: continue
            item[field+'_shapes']=len(pairs)
            item[field+'_lower_8_vs_2']=sum(z[3]<z[0] for z in pairs)
            item[field+'_strictly_falling']=sum(z[3]<z[2]<z[1]<z[0] for z in pairs)
            item[field+'_median_ratio_8_vs_2']=median(z[3]/z[0] for z in pairs)
            for i,e in enumerate((2,4,6,8)):
                item[field+'_median_1e'+str(e)]=median(z[i] for z in pairs)
        yield item


def dump(path,entries):
    entries=list(entries)
    if not entries: return
    with path.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for x in entries for k in x)),lineterminator='\n')
        writer.writeheader()
        writer.writerows(entries)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--legacy',action='store_true')
    p.add_argument('--history',type=Path,help='directory with the archived CUBE-balanced run')
    a=p.parse_args()
    prior={}
    if a.history:
        for r in records(a.history,True):
            prior.setdefault(str(r['id']),dict(digest=r['digest']))[r['mode']]=r['t']
    samples=list(records(a.run,a.legacy,prior))
    a.out.mkdir(parents=True,exist_ok=True)
    times=list(time_groups(samples))
    dump(a.out/'speed.csv',times)
    dump(a.out/'condition.csv',condition_groups(samples))
    dump(a.out/'below_gpu.csv',({k:t[k] for k in ('variant','mode','id','m','n','e','t','high','speed','sweeps')}
                                for t in samples if t['speed'] is not None and t['speed']<=1))
    with (a.out/'audit.json').open('w') as f:
        json.dump(dict(source='balance' if a.legacy else 'aspect',observations=len(samples),
                       trial_sha256=sha(a.run/'trials.jsonl.gz'),table_sha256=sha(a.run/'gpu_vs_npu.csv'),
                       cases=len({t['id'] for t in samples})),f,indent=2)
        f.write('\n')
    for e in times:
        if e['family']=='all' and e['cond_exp']=='all':
            print({k:e[k] for k in ('variant','mode','cases','npu_wins_over_gpu','speedup_vs_gpu_median',
                                    'speedup_vs_gpu_min','speedup_vs_previous_median')
                   if k in e})


if __name__=='__main__':
    main()
