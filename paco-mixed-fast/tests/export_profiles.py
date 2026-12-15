#!/usr/bin/env python3
"""Keep raw op CSV and diagnostic counters without input data, dumps or process logs."""
import argparse
import csv
import json
from pathlib import Path
import shutil
from collections import defaultdict
from profile_fast import gather, mixed_kernel_count
from summarize_fast import dump_csv


def describe(mode, index, total, right_after=0):
    if mode!='mixed':
        return mode
    if index==0:
        return 'initial_qr'
    if index==1:
        return 'fp16_seed'
    if index==total-1:
        return 'fp32_finish'
    if right_after:
        if index==right_after+2:
            return 'refresh_right_qr'
        if index==right_after+3:
            return 'refresh_left_qr'
        if index>right_after+3:
            index-=2
    return 'basis_qr_'+str(index-1)


def fractions(rows, actor):
    values=defaultdict(int)
    for r in rows:
        if r['actor']==actor:
            for k,v in r.items():
                if k.startswith(actor+'_') and v:
                    values[k]+=int(v)
    total=values[actor+'_total_cycles']
    if not total:
        raise ValueError('missing counters for '+actor)
    return {k.removesuffix('_cycles')+'_fraction':x/total for k,x in values.items()
            if k.endswith('_cycles') and not k.endswith('total_cycles')}


def export(source, out):
    out.mkdir(parents=True,exist_ok=True)
    stage_map={}
    per_sweep=[]
    expected=0
    identities=set()
    modes={p.name for p in (source/'msprof').iterdir() if p.is_dir()}
    for mode in sorted(modes):
        for kind in ('msprof','internal'):
            d=source/kind/mode
            target=out/kind/mode
            target.mkdir(exist_ok=True,parents=True)
            for name in ('command.json','metrics.json'):
                shutil.copyfile(d/name,target/name)
            cmd=json.loads((d/'command.json').read_text())
            identities.add(cmd['input_sha256'])
            metrics=json.loads((d/'metrics.json').read_text())
            if not mode.endswith('_fixed') and not metrics['converged']:
                raise ValueError('failed convergence '+str(d))
            if kind=='msprof':
                files=sorted(d.rglob('OpBasicInfo*.csv'))
                right=metrics.get('refresh_side')=='right'
                count=mixed_kernel_count(metrics['projection_steps'],right) if mode=='mixed' else 1
                if len(files)!=count:
                    raise ValueError('op count '+str(d))
                for i,info in enumerate(files):
                    dest=target/f'{i:02d}'
                    dest.mkdir(exist_ok=True)
                    stage=describe(mode,i,count,metrics['refresh_after'] if right else 0)
                    stage_map[dest.relative_to(out).as_posix()]=dict(mode=mode,stage=stage,index=i)
                    shutil.copyfile(info,dest/'OpBasicInfo.csv')
                    pipe=info.with_name(info.name.replace('OpBasicInfo','PipeUtilization'))
                    shutil.copyfile(pipe,dest/'PipeUtilization.csv')
                    expected+=1
                continue
            for n in ([1,3] if mode=='mixed' else [3]):
                path=d/f'stage{n}_profile.csv'
                shutil.copyfile(path,target/path.name)
                stage='fp16_seed' if n==1 else 'fp32_finish' if mode=='mixed' else mode
                stage_map[(target/path.name).relative_to(out).as_posix()]=dict(mode=mode,stage=stage)
                expected+=1
                with path.open() as f:
                    rows=list(csv.DictReader(f))
                by_sweep=defaultdict(list)
                for r in rows:
                    by_sweep[int(r['sweep'])].append(r)
                reported=(metrics['runs'][-1][f'stage{n}_sweeps'] if metrics.get('runs')
                          else metrics['sweeps'])
                if len(by_sweep)!=reported:
                    raise ValueError('counters disagree with reported sweeps '+str(path))
                for sweep,subset in sorted(by_sweep.items()):
                    if len(subset)!=60 or {r['format_version'] for r in subset}!={'1'}:
                        raise ValueError('incomplete actor set or version '+str(path))
                    for actor,c in [('aic',20),('aiv',40)]:
                        indexes={int(r['index']) for r in subset if r['actor']==actor}
                        if indexes!=set(range(c)):
                            raise ValueError('duplicate or missing actor '+str(path))
                    counts={k:sum(int(r[k] or 0) for r in subset) for k in
                            ('aiv_pairs_skipped','aiv_pairs_computed','aic_poll_iterations',
                             'aic_gram_job_calls','aic_apply_b_job_calls','aic_q_update_calls')}
                    per_sweep.append(dict(mode=mode,stage=stage,sweep=sweep,
                        **fractions(subset,'aic'),**fractions(subset,'aiv'),**counts))
    raw=gather(out)
    if len(identities)!=1 or len(raw)!=expected:
        raise ValueError('mixed input bytes or stale results')
    for kind,name in [('msprof','pipe_summary.csv'),('internal','counter_summary.csv')]:
        entries=[{**stage_map[key],**data} for key,data in sorted(raw.items())
                 if key.startswith(kind+'/')]
        dump_csv(out/name,list(entries[0]),entries)
    dump_csv(out/'sweeps.csv',list(per_sweep[0]),per_sweep)
    print(expected,'profiles,',len(per_sweep),'complete sweeps')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    export(args.source,args.out)
