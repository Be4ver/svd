#!/usr/bin/env python3
"""Compare per-AIC Cube time and Jacobi calls with identical inputs and flags."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, pstdev
import shutil
import tempfile
from types import SimpleNamespace

from benchmark_balance import cases_from_csv, make_input
from export_profiles import export
from profile_fast import capture, mixed_kernel_count, pipes


def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def lane_count(worker, jobs, schedule, sweep=0):
    # As in the kernel, first assign one worker per AIC, then the other.
    rank = worker//2 + (worker%2)*20
    rounds = 2*jobs - 1
    balanced = schedule == 'balanced'
    tasks = jobs*rounds if balanced else jobs
    if schedule != 'static':
        rank = (rank - sweep*tasks) % 40
    return ((tasks + 39 - rank)//40) * (1 if balanced else rounds)


def core_count(core, jobs, schedule, sweep=0):
    if schedule != 'balanced':
        rank = (core - sweep*jobs) % 20 if schedule == 'sweep' else core
        return ((jobs+19-rank)//20)*(2*jobs-1)
    tasks = jobs*(2*jobs-1)
    return (tasks+19-(core-sweep*tasks)%20)//20


def collect_cores(root, stage):
    diag = root/'internal'/'mixed'
    op = root/'msprof'/'mixed'
    metrics = json.loads((diag/'metrics.json').read_text())
    production = json.loads((op/'metrics.json').read_text())
    key = f'stage{stage}'
    for field in (key+'_block', key+'_pair_schedule', 'rows', 'cols', 'compute_u',
                  'projection_steps', 'refresh_side', 'refresh_after'):
        if production[field] != metrics[field]:
            raise ValueError('profile configuration mismatch '+field)
    sweeps = metrics['runs'][0][key+'_sweeps']
    if production['runs'][0][key+'_sweeps'] != sweeps:
        raise ValueError('profile convergence mismatch')
    jobs = (metrics['cols']+2*metrics[key+'_block']-1)//(2*metrics[key+'_block'])
    calls = read(diag/(key+'_profile.csv'))
    count = mixed_kernel_count(metrics['projection_steps'],metrics['refresh_side']=='right')
    index = 1 if stage == 1 else count-1
    kernel = op/f'{index:02d}'
    data = pipes(kernel/'OpBasicInfo.csv')
    if not data['use_pipe_ratios']:
        raise ValueError('long trace, cannot use Cube counters')
    pipes_raw = read(kernel/'PipeUtilization.csv')
    aic = [r for r in pipes_raw if r['sub_block_id']=='cube0']
    if sorted(int(r['block_id']) for r in aic) != list(range(20)):
        raise ValueError('incomplete AIC set')
    schedule = metrics[key+'_pair_schedule']
    if schedule not in ('static','sweep','balanced'):
        raise ValueError('unknown schedule')
    vec = []
    for row in pipes_raw:
        if row['sub_block_id'] not in ('vector0', 'vector1'):
            continue
        core = int(row['block_id'])
        worker = 2*core + int(row['sub_block_id'][-1])
        work = [r for r in calls if r['actor']=='aiv' and int(r['index'])==worker]
        if sorted(int(r['sweep']) for r in work) != list(range(sweeps)):
            raise ValueError('incomplete AIV counters')
        for r in work:
            expected = lane_count(worker, jobs, schedule, int(r['sweep']))
            if (int(r['aiv_pairs_computed']) + int(r['aiv_pairs_skipped']) != expected or
                    int(r['aiv_parameters_calls']) != int(r['aiv_pairs_computed'])):
                raise ValueError('wrong task count for worker '+str(worker))
        def aiv_total(k):
            return sum(int(r['aiv_'+k]) for r in work)
        entry = dict(worker=worker, core=core, scheduled=sum(
                     lane_count(worker,jobs,schedule,i) for i in range(sweeps)),
                     computed=aiv_total('pairs_computed'), skipped=aiv_total('pairs_skipped'),
                     vector_ms=float(row['aiv_vec_time(us)'])/1000,
                     vector_ratio=float(row['aiv_vec_ratio']))
        for metric in ('wait_version','wait_gram_ack','wait_apply_ack','parameters_job'):
            entry[metric+'_fraction'] = aiv_total(metric+'_cycles')/aiv_total('total_cycles')
        vec.append(entry)
    vec.sort(key=lambda r: r['worker'])
    if [r['worker'] for r in vec] != list(range(40)) or len(calls)!=sweeps*60:
        raise ValueError('incomplete actor set')
    out = []
    for row in aic:
        core = int(row['block_id'])
        work = [r for r in calls if r['actor']=='aic' and int(r['index'])==core]
        if sorted(int(r['sweep']) for r in work) != list(range(sweeps)):
            raise ValueError('incomplete AIC counters')
        counts = [core_count(core,jobs,schedule,i) for i in range(sweeps)]
        for r in work:
            actual = int(r['aic_positive_apply_requests'])+int(r['aic_negative_apply_requests'])
            if actual != counts[int(r['sweep'])]:
                raise ValueError('wrong task count for core '+str(core))
        def total(k):
            return sum(int(r['aic_'+k]) for r in work)
        if (sum(vec[2*core+lane]['computed'] for lane in range(2)) != total('gram_job_calls')
                or total('apply_b_job_calls') != total('positive_apply_requests')
                or total('q_update_calls') != (total('apply_b_job_calls') if stage==3 else 0)):
            raise ValueError('AIC/AIV handoff mismatch')
        out.append(dict(core=core, scheduled=sum(counts),
                        min_per_sweep=min(counts), max_per_sweep=max(counts),
                        gram=total('gram_job_calls'), apply_b=total('apply_b_job_calls'),
                        apply_q=total('q_update_calls'), cube_ms=float(row['aic_cube_time(us)'])/1000,
                        cube_ratio=float(row['aic_cube_ratio']), task_ms=data['duration_us']/1000))
    return sorted(out, key=lambda r: r['core']), vec


def summarize(root, destination=None):
    summary, cores, lanes = [], [], []
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        variants = {d.name for d in folder.iterdir() if d.is_dir()}
        if len(variants)!=2 or 'static' not in variants or not variants <= {'static','sweep','balanced','auto'}:
            raise ValueError('expected two schedules in '+str(folder))
        candidate, = variants-{'static'}
        for stage in (1, 3):
            totals = []
            inputs = set()
            outputs = []
            for variant in ('static', candidate):
                d = folder/variant
                for kind in ('internal', 'msprof'):
                    command = json.loads((d/kind/'mixed'/'command.json').read_text())
                    inputs.add(command['input_sha256'])
                    outputs.append(command['output_sha256'])
                rows, vec = collect_cores(d, stage)
                actual = json.loads((d/'internal'/'mixed'/'metrics.json').read_text())
                selected = actual[f'stage{stage}_pair_schedule']
                block = actual[f'stage{stage}_block']
                jobs = (actual['cols']+2*block-1)//(2*block)
                auto = 'balanced' if jobs > (20 if stage==1 else 32) else 'sweep'
                if selected != (auto if variant=='auto' else variant):
                    raise ValueError('unexpected pair schedule in '+str(d))
                label = dict(case=folder.name, stage=stage, schedule=selected)
                cores.extend(dict(**label, **r) for r in rows)
                lanes.extend(dict(**label, **r) for r in vec)
                info = dict(**label, task_ms=rows[0]['task_ms'],
                            min_per_sweep=min(r['min_per_sweep'] for r in rows),
                            max_per_sweep=max(r['max_per_sweep'] for r in rows))
                totals.append([sum(r[k] for r in rows) for k in ('gram', 'apply_b', 'apply_q')])
                for key in ('scheduled', 'gram', 'apply_b', 'apply_q', 'cube_ms', 'cube_ratio',
                            'aiv_scheduled', 'aiv_computed', 'aiv_vector_ms'):
                    x = ([r[key[4:]] for r in vec] if key.startswith('aiv_') else [r[key] for r in rows])
                    info[key+'_min'] = min(x)
                    info[key+'_max'] = max(x)
                    info[key+'_mean'] = mean(x)
                    info[key+'_cv'] = pstdev(x)/mean(x) if mean(x) else None
                summary.append(info)
            if len(inputs)!=1 or totals[0]!=totals[1]:
                raise ValueError('different inputs or different work in '+folder.name)
            if set(outputs[0])!={'Q.bin','Q_order.bin','Vt.bin','B_rot.bin','sigma.bin'} or any(
                    item!=outputs[0] for item in outputs):
                raise ValueError('partial or different factor bytes in '+folder.name)
    target = destination or root
    write(target/'cores.csv', cores)
    write(target/'lanes.csv', lanes)
    write(target/'balance.csv', summary)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--binary', type=Path)
    p.add_argument('--diag-binary', type=Path)
    p.add_argument('--input-root', type=Path)
    source = p.add_mutually_exclusive_group()
    source.add_argument('--cases', nargs='+')
    source.add_argument('--csv', type=Path)
    p.add_argument('--case-ids', nargs='+', type=int)
    p.add_argument('--generator', type=Path)
    p.add_argument('--schedule', choices=['balanced','sweep','auto'], default='balanced')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--summary-only', action='store_true')
    a = p.parse_args()
    if not a.summary_only:
        if not a.binary or not a.diag_binary:
            p.error('both binaries are required for capture')
        if a.csv:
            if not a.case_ids or not a.generator:
                p.error('select --case-ids and provide --generator to profile a CSV subset')
            cases = [case for case, _ in cases_from_csv(a.csv,a.case_ids)]
        elif a.case_ids:
            p.error('--case-ids requires --csv')
        else:
            cases = a.cases or ['kappa1e4_4096','kappa1e8_8192']
        a.out.mkdir(parents=True, exist_ok=False)
        for case in cases:
            with tempfile.TemporaryDirectory() as tmp:
                data, m, n = make_input(case, Path(tmp), a.generator, a.input_root)
                for schedule in ('static', a.schedule):
                    raw = Path(tmp)/schedule
                    args = SimpleNamespace(input_dir=data, size=n, rows=m, binary=a.binary,
                                           diag_binary=a.diag_binary, out=raw, pair_schedule=schedule)
                    try:
                        for diag in (False, True):
                            capture(args, 'mixed', diag)
                        export(raw, a.out/case/schedule)
                    except Exception:
                        # Retain failure logs only. Large data stay in the temporary directory.
                        for path in raw.rglob('run.log'):
                            target = a.out/case/schedule/path.relative_to(raw)
                            target.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(path, target)
                        raise
    summarize(a.out)


if __name__ == '__main__':
    main()
