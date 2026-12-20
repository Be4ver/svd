#!/usr/bin/env python3
"""Check and summarize CPU studies separately from all time measurements."""
import argparse
from collections import defaultdict
import gzip
import json
import math
from pathlib import Path
from statistics import median

from report import ROOT, COUNTS, ERRORS, fmt, require, table
from report_compact import digest, read


def digits(rows,history):
    from projection_digits import grid, verify
    require(sorted(r['case_id'] for r in rows)==grid(history) and len({r['generator'] for r in rows})==1,
            'incomplete digit grid or inconsistent generators')
    cases=[]
    groups=defaultdict(list)
    keys=(*ERRORS,'project_relative','project_peak','s_tail_error','actual_cond')
    for r in sorted(rows,key=lambda row:row['case_id']):
        verify(r,history[r['case_id']])
        shape='square' if r['m']==r['n'] else 'rect64' if r['n']==64 else 'rect320' if r['n']==320 else 'rect'
        require(r['side']==('left' if shape=='square' else 'right'),'wrong projection side')
        for label,d in [('six',6),('seven',7)]:
            row={k:r[k] for k in ('case_id','m','n','cond_exp','side')}
            row.update(digits=d,**{k:fmt(r[label][k]) for k in keys})
            cases.append(row)
            groups[(shape,r['cond_exp'],d)].append(r[label])
    summary=[]
    for (shape,c,d),items in sorted(groups.items()):
        row=dict(shape=shape,cond_exp=c,digits=d,cases=len(items))
        for k in keys:
            row['median_'+k]=fmt(median(x[k] for x in items))
            row['worst_'+k]=fmt(max(x[k] for x in items))
        summary.append(row)
    return {'digits_cases.csv':table(cases),'digits_groups.csv':table(summary)}


def projection(rows,history):
    from projected_qr import audit
    audit(rows,history)
    expected={i for i,p in history.items() if int(p['source_row']['n'])==64 and int(p['source_row']['m'])>64}
    require({r['case_id'] for r in rows}==expected and len({r['generator'] for r in rows})==1,
            'incomplete projected QR grid or inconsistent generators')
    cases=[]
    groups=defaultdict(list)
    for r in sorted(rows,key=lambda x:x['case_id']):
        g=r['guard']
        require(math.isfinite(r['scaled_condition']) and r['scaled_condition']>=1 and
                (g['decision']!=1 or 32<=g['measure']<=256),'invalid column scaling or decision')
        for method in ('householder','guarded'):
            e=r[method]
            case=dict(case_id=r['case_id'],m=r['m'],n=64,cond_exp=r['cond_exp'],method=method,
                      scaled_condition=fmt(r['scaled_condition']),decision=g['decision'] if method=='guarded' else 0,
                      inverse_measure=g.get('measure','') if method=='guarded' else '')
            case.update({k:fmt(e[k]) for k in ERRORS})
            cases.append(case)
            groups[(r['cond_exp'],method)].append(r)
    totals=[]
    for (cond,method),items in sorted(groups.items()):
        row=dict(cond_exp=cond,method=method,cases=len(items),
                 accepted=sum(r['guard']['decision']==1 for r in items) if method=='guarded' else '',
                 max_scaled_condition=fmt(max(r['scaled_condition'] for r in items)))
        for k in ERRORS:
            row['median_'+k]=fmt(median(r[method][k] for r in items))
            row['worst_'+k]=fmt(max(r[method][k] for r in items))
        totals.append(row)
    return {'projected_cases.csv':table(cases),'projected_groups.csv':table(totals)}


def retained(rows,history):
    from factor_trial import plans
    expected=sorted(i for i,r in history.items() if int(r['source_row']['n']) in (64,320)
                    and int(r['source_row']['m'])>int(r['source_row']['n']))
    require(len(expected)==244 and sorted(r['case_id'] for r in rows)==expected,
            'missing or duplicate rectangular inputs')
    require(len({(r['solver_sha256'],r['generator_sha256']) for r in rows})==1,
            'inconsistent work models or generators')
    sources=[digest(p) for p in ('factor_trial.py','experiment.py','compact_trial.py','compact_layout.cpp')]
    cases=[]
    groups=defaultdict(list)
    counts=('slots',*COUNTS)
    for r in sorted(rows,key=lambda item:item['case_id']):
        i,n,b=r['case_id'],r['n'],r['finish_block']
        orig=history[i]
        nb=2*((n+2*b-1)//(2*b))
        variants=plans(n)
        trials=r['results']
        require(set(trials)==set(variants) and r['scope']=='cpu_work_only'
                and orig['input_sha256']==r['input_sha256'] and orig['case']==r['case']
                and (r['source_sha256'],r['experiment_sha256'])==tuple(sources[:2])
                and all(int(orig['source_row'][k])==r[k] for k in ('m','n','cond_exp','seed'))
                and r['seed_block']==orig['seed_block'] and b==orig['finish_block'],
                f'inconsistent source or data for retained right basis {i}')
        for name,t in sorted(trials.items()):
            why=f'wrong right basis result {i} {name}'
            seed,retain,steps=variants[name]
            h=t['active_history']
            width=max(1,nb//8) if n==320 else 0
            p=4 if width else 0
            full=nb*(nb-1)//2
            slots=p*width*nb+(len(h)-p)*full
            pad=p*width*(width+1)//2
            require([t['compact_source'],t['layout_source']]==sources[2:] and
                    t['variant']==name and t['seed_policy']==seed and t['retained']==retain
                    and t['steps']==steps and not any(k.endswith('_ms') for k in t)
                    and t['passes']==p and t['radius']==width and t['converged']
                    and p<len(h)==t['sweeps']<=40 and h[-1]==0
                    and all(0<v<=full for v in h[p:-1])
                    and all(0<=v<=width*nb-width*(width+1)//2 for v in h[:p])
                    and t['slots']==slots and t['padding']==pad and full<=t['gram']<=slots-pad
                    and t['diagonal_hits']<=t['gram'] and sum(h)==t['b_updates']<=t['gram']
                    and t['b_updates']<=t['rounds']<=t['pivots']<=b*t['rounds'],why)
            for k in COUNTS[1:]:
                values=t[k+'_by_core']
                require(len(values)==20 and all(type(v) is int and v>=0 for v in values)
                        and sum(values)==t[k],why)
            err=t['accuracy']
            # Keep poor seed experiments visible. They do not select the production policy.
            require(all(math.isfinite(v) and v>=0 for v in err.values())
                    and not err['uv_sign_mismatches'] and err['s_mean']<=err['s_max']
                    and err['u_mean']<=err['u_max'] and err['v_mean']<=err['v_max']
                    and max(err[k] for k in ('u_orth','v_orth','reconstruction'))<1e-3,why)
            ref='qr_retained' if n==64 else f'{seed}_restored_{steps}'
            record={k:r[k] for k in ('case_id','m','n','cond_exp')}
            record.update(variant=name,control=ref,steps=steps)
            for k in counts:
                record[k]=t[k]
                record['base_'+k]=trials[ref][k]
            record.update({k:fmt(err[k]) for k in ERRORS})
            cases.append(record)
            for cond in (0,r['cond_exp']):
                groups[(n,cond,name)].append(record)
    summary=[]
    for (n,c,name),items in sorted(groups.items()):
        group=dict(n=n,cond_exp=c or 'all',variant=name,cases=len(items),control=items[0]['control'])
        for k in counts:
            before=sum(x['base_'+k] for x in items)
            group[k]=sum(x[k] for x in items)
            group[k+'_pct']=round(100*(group[k]/before-1),4) if before else ''
            group[k+'_better']=sum(x[k]<x['base_'+k] for x in items)
            group[k+'_worse']=sum(x[k]>x['base_'+k] for x in items)
        for k in ERRORS:
            group['median_'+k]=fmt(median(float(x[k]) for x in items))
            group['worst_'+k]=fmt(max(float(x[k]) for x in items))
        summary.append(group)
    return {'retained_cases.csv':table(cases),'retained_groups.csv':table(summary)}


def growth(rows,history):
    from grow_trial import experiments
    options=experiments()
    studies=defaultdict(dict)
    source=[digest(p) for p in ('experiment.py','compact_trial.py','compact_layout.cpp','grow_trial.py')]
    require(len({(r['solver_sha256'],r['generator_sha256']) for r in rows})==1,'mixed binaries or generators')
    for r in rows:
        i,name=r['case_id'],r['variant']
        msg=f'inconsistent growth record {i} {name}'
        prior=history[i]
        n,b=r['n'],r['finish_block']
        nb=2*((n+2*b-1)//(2*b))
        require(name in options and name not in studies[i] and
                not any(k.endswith('_ms') for k in r) and r['scope']=='cpu_work_only' and
                [r[k] for k in ('source_sha256','compact_source','layout_source','growth_source')]==source and
                prior['case']==r['case'] and prior['input_sha256']==r['input_sha256'] and
                all(int(prior['source_row'][k])==r[k] for k in ('seed','cond_exp','m','n')) and
                b==prior['finish_block']==32 and r['seed_block']==prior['seed_block'] and n==r['m'] and
                r['steps']==4 and not r['sort'] and r['seed_policy']==r['finish_policy']=='anti',msg)
        widths=[max(1,nb//d) for d in options[name][2]]
        passes=len(widths)
        h=r['active_history']
        total=nb*(nb-1)//2
        slots=sum(widths)*nb+(len(h)-passes)*total
        pad=sum(w*(w+1)//2 for w in widths)
        require(r['passes']==passes and r['radius']==widths and passes<len(h)==r['sweeps']<=40 and
                r['converged'] and h[-1]==0 and all(0<v<=total for v in h[passes:-1]) and
                all(0<=h[s]<=nb*w-w*(w+1)//2 for s,w in enumerate(widths)) and
                slots==r['slots'] and pad==r['padding'] and total<=r['gram']<=slots-pad and
                r['diagonal_hits']<=r['gram'] and sum(h)==r['b_updates']<=r['gram'] and
                r['b_updates']<=r['rounds']<=r['pivots']<=b*r['rounds'],msg)
        for key in COUNTS[1:]:
            a=r[key+'_by_core']
            require(len(a)==20 and all(type(v) is int and v>=0 for v in a) and sum(a)==r[key],msg)
        err=r['accuracy']
        require(r['reference'] and all(math.isfinite(x) and x>=0 for x in err.values()) and
                not err['uv_sign_mismatches'] and err['s_mean']<=err['s_max'] and err['u_mean']<=err['u_max']
                and max(err[k] for k in ('s_max','u_orth','v_orth','reconstruction'))<1e-3,msg)
        studies[i][name]=r
    records=[]
    groups=defaultdict(list)
    counts=('slots',*COUNTS)
    for i,tests in sorted(studies.items()):
        require(set(tests)==set(options),f'incomplete growth controls for {i}')
        baseline=tests['p4d16']
        for name,r in sorted(tests.items()):
            record=dict(case_id=i,n=r['n'],cond_exp=r['cond_exp'],variant=name,
                        width_by_sweep=' '.join(map(str,r['radius'])))
            for k in counts:
                record[k]=r[k]
                record['baseline_'+k]=baseline[k]
            record.update({k:fmt(r['accuracy'][k]) for k in ERRORS})
            records.append(record)
            groups[(r['cond_exp'],name)].append(record)
    totals=[]
    for (cond,name),items in sorted(groups.items()):
        group=dict(cond_exp=cond,variant=name,cases=len(items))
        for k in counts:
            before=sum(x['baseline_'+k] for x in items)
            group[k+'_pct']=round(100*(sum(x[k] for x in items)/before-1),4) if before else ''
            group[k+'_better']=sum(x[k]<x['baseline_'+k] for x in items)
            group[k+'_worse']=sum(x[k]>x['baseline_'+k] for x in items)
        for k in ERRORS:
            group['worst_'+k]=fmt(max(float(x[k]) for x in items))
        totals.append(group)
    return {'growth_cases.csv':table(records),'growth_groups.csv':table(totals)}


def medium(rows,history):
    from medium_trial import plans
    shapes={(m,n) for n in (576,832,1088,1600,2112) for m in (n+256,4160,8000)}
    shapes.update((8000,n) for n in (3136,4160,5184))
    grid={(m,n,e) for m,n in shapes for e in (2,4,6,8)}
    require(len(rows)==len(grid) and {(r['m'],r['n'],r['cond_exp']) for r in rows}==grid
            and len({(r['generator_sha256'],r['solver_sha256']) for r in rows})==1,
            'missing paired case or inconsistent generator or solver')
    sources=[digest(f) for f in ('medium_trial.py','experiment.py','compact_trial.py','compact_layout.cpp')]
    cases=[]
    grouped=defaultdict(list)
    counts=('gram','b_updates','rounds','pivots','sweeps')
    for row in sorted(rows,key=lambda r:r['case_id']):
        i,n,m=row['case_id'],row['n'],row['m']
        prior=history[i]
        b=row['finish_block']
        nb=2*((n+2*b-1)//(2*b))
        w=max(1,nb//16)
        total=nb*(nb-1)//2
        options=plans(n)
        results=row['results']
        msg=f'inconsistent input, source or plan for {i}'
        require(row['scope']=='cpu_work_only' and prior['case']==row['case'] and
                prior['input_sha256']==row['input_sha256'] and
                all(row[k]==int(prior['source_row'][k]) for k in ('seed','cond_exp','m','n')) and
                all(prior[k]==row[k] for k in ('seed_block','finish_block')) and
                [row['source_sha256'],row['experiment_sha256']]==sources[:2] and
                set(results)==set(options),msg)
        for name,plan in options.items():
            r=results[name]
            h=r['active_history']
            a=r['accuracy']
            require(name==r['variant'] and plan==(r['seed_policy'],r['retained'],r['steps'])
                    and [r['compact_source'],r['layout_source']]==sources[2:]
                    and not any(k.endswith('_ms') for k in r) and r['passes']==4
                    and r['radius']==w and 4<len(h)==r['sweeps']<=40 and r['converged']
                    and h[-1]==0 and all(0<v<=total for v in h[4:-1])
                    and all(0<=v<=nb*w-w*(w+1)//2 for v in h[:4])
                    and r['slots']==4*nb*w+(len(h)-4)*total and r['padding']==2*w*(w+1)
                    and total<=r['gram']<=r['slots']-r['padding']
                    and r['diagonal_hits']<=r['gram'] and sum(h)==r['b_updates']<=r['gram']
                    and r['b_updates']<=r['rounds']<=r['pivots']<=b*r['rounds'],msg+' '+name)
            for k in COUNTS[1:]:
                cores=r[k+'_by_core']
                require(len(cores)==20 and all(type(x) is int and x>=0 for x in cores)
                        and sum(cores)==r[k],msg)
            require(all(math.isfinite(v) and v>=0 for v in a.values()) and
                    a['uv_sign_mismatches']==0 and a['s_mean']<=a['s_max'] and a['u_mean']<=a['u_max']
                    and max(a[k] for k in ('s_max','u_orth','v_orth','reconstruction'))<1e-3,
                    'failed accuracy '+str(i)+' '+name)
            line=dict(case_id=i,m=m,n=n,cond_exp=row['cond_exp'],seed=row['seed'],variant=name,
                      seed_policy=plan[0],retain_right=int(plan[1]),steps=plan[2],finish_block=b)
            line.update({k:r[k] for k in counts})
            line.update({k+'_vs_aspect':fmt(r[k]/results['aspect'][k]) for k in counts})
            line.update({k:fmt(a[k]) for k in (*ERRORS,'s_tail_error','actual_cond')})
            cases.append(line)
            for group in ('all','n'+str(n),'k'+str(row['cond_exp'])):
                grouped[group,name].append((results['aspect'],r))
    summary=[]
    for (group,name),samples in sorted(grouped.items()):
        out=dict(group=group,variant=name,count=len(samples))
        for k in counts:
            out[k+'_ratio']=fmt(sum(y[k] for _,y in samples)/sum(x[k] for x,_ in samples))
            out[k+'_reduced']=sum(y[k]<x[k] for x,y in samples)
        for k in (*ERRORS,'s_tail_error'):
            out['max_'+k]=fmt(max(y['accuracy'][k] for x,y in samples))
        summary.append(out)
    return {'medium_cases.csv':table(cases),'medium_groups.csv':table(summary)}


def fixedsquare(rows,history):
    from condition_trial import BLOCKS
    grid={(n,e) for n in BLOCKS for e in (0,2,3,4,5,6,7,8)}
    require(len(rows)==len(grid) and len({r['input_sha256'] for r in rows})==len(grid) and
            len({(r['generator_sha256'],r['solver_sha256']) for r in rows})==1,'bad square series')
    sources=[digest(f) for f in ('condition_trial.py','experiment.py','compact_trial.py','compact_layout.cpp')]
    cases=[]
    for r in sorted(rows,key=lambda x:int(x['source_row']['case_id'])):
        s=r['source_row']
        n,e,i=(int(s[k]) for k in ('n','cond_exp','case_id'))
        grid.remove((n,e))
        b0,b,steps=BLOCKS[n]
        nb=2*((n+2*b-1)//(2*b))
        width=max(1,nb//16)
        total=nb*(nb-1)//2
        h,a=r['active_history'],r['accuracy']
        msg='invalid fixed-seed model '+str(i)
        require(r['scope']=='cpu_work_only' and not any(k.endswith('_ms') for k in r) and
                s['suite']=='supplement' and s['m']==s['n'] and int(s['cond'])==10**e and
                int(s['seed'])==2108 and int(s['batch'])==1 and s['dtype']=='float32' and
                (r['seed_block'],r['finish_block'],r['steps'])==(b0,b,steps) and
                [r[k] for k in ('source_sha256','experiment_sha256','compact_source','layout_source')]==sources
                and r['radius']==width and r['passes']==4 and 4<len(h)==r['sweeps']<=40 and
                r['converged']==(h[-1]==0) and r['slots']==4*width*nb+total*(len(h)-4) and
                r['padding']==2*width*(width+1) and total<=r['gram']<=r['slots']-r['padding']
                and sum(h)==r['b_updates']<=r['gram'] and
                r['b_updates']<=r['rounds']<=r['pivots']<=b*r['rounds'],msg)
        for k in COUNTS[1:]:
            cores=r[k+'_by_core']
            require(len(cores)==20 and all(type(x) is int and x>=0 for x in cores) and sum(cores)==r[k],msg)
        for side in ('first','final'):
            c=r[side]
            require(0<=c['count']<=n*(n-1)//2 and 0<=c['peak']<=1+1e-12 and
                    c['fraction']==c['count']/(n*(n-1)/2),msg)
        require(all(math.isfinite(v) and v>=0 for v in a.values()) and
                (a.get('cluster_size')==n)==(e==0) and ('u_max' not in a)==(e==0),msg)
        line=dict(case_id=i,n=n,cond_exp=e,seed=s['seed'],input_sha256=r['input_sha256'],
                  steps=steps,first_active=fmt(r['first']['fraction']),final_active=fmt(r['final']['fraction']),
                  converged=r['converged'],active_history='/'.join(map(str,h)))
        line.update({k:r[k] for k in COUNTS})
        line.update({k:fmt(a[k]) if k in a else '' for k in (*ERRORS,'actual_cond','s_tail_error',
                                                              'u_subspace_rms','v_subspace_rms','uv_sign_mismatches')})
        cases.append(line)
    require(not grid,'missing square condition')
    return {'fixedsquare_cases.csv':table(cases)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    studies=dict(projected=projection,growth=growth,digits=digits,retained=retained,medium=medium,fixedsquare=fixedsquare)
    p.add_argument('study',choices=studies)
    p.add_argument('--raw',type=Path)
    p.add_argument('--write',action='store_true')
    p.add_argument('--history',type=Path,default=ROOT/'evidence/balance/full/trials.jsonl.gz')
    p.add_argument('--out',type=Path,default=ROOT/'evidence/aspect/work')
    a=p.parse_args()
    history={int(r['source_row']['case_id']):r for r in read(a.history)}
    dest=a.out/(a.study+'.jsonl.gz')
    rows=[json.loads(f.read_text()) for f in sorted(a.raw.glob('*.json'))] if a.raw else read(dest)
    tables=studies[a.study](rows,history)
    if a.raw:
        a.out.mkdir(parents=True,exist_ok=True)
        data=''.join(json.dumps(r,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n' for r in rows)
        dest.write_bytes(gzip.compress(data.encode(),mtime=0))
    for name,content in tables.items():
        path=a.out/name
        if a.raw or a.write:
            path.write_bytes(content)
        require(path.read_bytes()==content,'out of date '+name)
        print(name,len(content.splitlines())-1,'verified')


if __name__=='__main__':
    main()
