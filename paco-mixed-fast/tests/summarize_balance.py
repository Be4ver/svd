#!/usr/bin/env python3
"""Summarize batch-one paired measurements. No device or network access required."""
import argparse
import csv
import html as escaping
import json
import os
from pathlib import Path
from statistics import median

from balance_table import read_records, validate


ROOT = Path(__file__).resolve().parents[1]


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def summary(path):
    binary = json.loads((path/'manifest.json').read_text())['worker']
    published = {int(r['case_id']):r for r in read_csv(path/'gpu_vs_npu.csv')}
    groups = {}
    for r in read_records(path/'trials.jsonl.gz'):
        source = r['source_row']
        for result in validate(r, binary):
            result['case_id'] = int(source['case_id'])
            result['gpu_ms'] = float(source[f"time_{result['mode']}_ms"])
            before = published[result['case_id']].get(f"npu_previous_{result['mode']}_ms")
            result['previous_ms'] = float(before) if before else None
            result['residual'] = r['probe_residual']
            first = 'static' if r[result['mode']][0]['variant']=='baseline' else 'auto'
            tags = [('overall', 'all'), ('columns', source['n']), ('cond_exp', source['cond_exp']),
                    ('shape', 'square' if source['m']==source['n'] else 'tall'),
                    ('finish', result['candidate_stage3']), ('first', first)]
            for group, key in tags:
                groups.setdefault((group, key, result['mode']), []).append(result)
    def order(group_key):
        group, key, mode = group_key
        priority = ('overall','finish','shape','cond_exp','first','columns')
        return priority.index(group), int(key) if group in ('columns','cond_exp') else key, mode=='noU'

    for group, key, mode in sorted(groups,key=order):
        rows = groups[group,key,mode]
        times = [r['speedup_total'] for r in rows]
        old = sum(r['baseline_ms'] for r in rows)
        new = sum(r['candidate_ms'] for r in rows)
        previous = [r['previous_ms'] for r in rows if r['previous_ms'] is not None]
        if previous and len(previous)!=len(rows):
            raise ValueError('only part of the group has a historical reference')
        worst_probe = max(rows,key=lambda r:r['residual'])
        yield dict(group=group, value=key, mode=mode, cases=len(rows),
                   faster=sum(x>1 for x in times), above_1_01=sum(x>1.01 for x in times),
                   below_0_99=sum(x<0.99 for x in times),
                   min_speedup=min(times), worst_id=rows[times.index(min(times))]['case_id'],
                   median_speedup=median(times), max_speedup=max(times),
                   best_id=rows[times.index(max(times))]['case_id'],
                   sum_static_ms=old, sum_auto_ms=new, speedup_from_sums=old/new,
                   median_seed_speedup=median(r['speedup_seed'] for r in rows),
                   median_finish_speedup=median(r['speedup_finish'] for r in rows),
                   sum_static_seed_ms=sum(r['baseline_seed_ms'] for r in rows),
                   sum_auto_seed_ms=sum(r['candidate_seed_ms'] for r in rows),
                   sum_static_finish_ms=sum(r['baseline_finish_ms'] for r in rows),
                   sum_auto_finish_ms=sum(r['candidate_finish_ms'] for r in rows),
                   median_previous_speedup=median(r['previous_ms']/r['candidate_ms'] for r in rows) if previous else None,
                   previous_speedup_from_sums=sum(previous)/new if previous else None,
                   median_gpu_speedup=median(r['gpu_ms']/r['candidate_ms'] for r in rows),
                   faster_than_gpu=sum(r['gpu_ms']>r['candidate_ms'] for r in rows),
                   max_probe_residual=worst_probe['residual'], max_probe_id=worst_probe['case_id'])


def html(data, destination=ROOT/'docs/balance-report.html'):
    # Inline only numeric columns and known schedule names, never untrusted HTML.
    cases, csv_cases = [], {}
    for r in read_csv(data/'full/gpu_vs_npu.csv'):
        row = [int(r[k]) for k in ('case_id','m','n','cond_exp','npu_finish_sweeps')]
        key = f"gen{row[3]}_{row[1]}_{row[2]}_{int(r['seed'])}"
        csv_cases[key] = f"csv{row[0]}_{row[1]}_{row[2]}_{row[3]}"
        row += [r['npu_seed_schedule'],r['npu_finish_schedule']]
        for mode in ('withU','noU'):
            row += [float(r[f'{name}_{mode}_ms']) for name in ('time','npu_static','npu_mixed')]
        cases.append(row)
    profiles, lanes = [], []
    for name in ['profiles', 'profiles_extra', 'profiles_gpu']:
        if not (data/name/'cores.csv').exists():
            continue
        for r in read_csv(data/name/'cores.csv'):
            case = csv_cases[r['case']] if name=='profiles_gpu' else r['case']
            profiles.append([case,int(r['stage']),r['schedule'],int(r['core']),
                             int(r['scheduled']),int(r['gram']),int(r['apply_b']),int(r['apply_q']),
                             float(r['cube_ms']),float(r['task_ms'])])
        for r in read_csv(data/name/'lanes.csv'):
            case = csv_cases[r['case']] if name=='profiles_gpu' else r['case']
            lanes.append([case,int(r['stage']),r['schedule'],int(r['worker']),
                          int(r['scheduled']),int(r['computed']),int(r['skipped']),float(r['vector_ms'])])
    if not profiles:
        raise ValueError('include at least one per-core profile directory to build the report')
    template = Path(__file__).with_name('balance_report.html.in').read_text(encoding='utf8')
    def payload(values):
        return json.dumps(values, separators=(',',':'),allow_nan=False).replace('<','\\u003c')
    def link(path):
        return escaping.escape(Path(os.path.relpath(path.resolve(), destination.parent.resolve())).as_posix())
    template = template.replace('../evidence/balance/', link(data)+'/')
    template = template.replace('href="BALANCE.md"', 'href="'+link(ROOT/'docs/BALANCE.md')+'"')
    return (template.replace('@@TRIALS@@',payload(cases)).replace('@@PROFILES@@',payload(profiles))
            .replace('@@LANES@@',payload(lanes)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=ROOT/'evidence/balance')
    p.add_argument('--html', type=Path, default=ROOT/'docs/balance-report.html')
    a = p.parse_args()
    rows = list(summary(a.data/'full'))
    with (a.data/'full/summary.csv').open('w', newline='',encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    a.html.write_bytes(html(a.data,a.html).encode('utf8'))
    for row in rows:
        if row['group'] == 'overall':
            print(row)


if __name__ == '__main__':
    main()
