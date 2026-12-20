#!/usr/bin/env python3
"""Read-only replay of the paired measurements and per-core accounting."""
import csv
import hashlib
import json
import math
from pathlib import Path
import tempfile
from xml.etree import ElementTree

from benchmark_balance import gpu_row, summarize
from balance_table import read_records, table
from benchmark_fast import sha
from check_balance_device import CASES
from plot_balance import draw
from profile_balance import summarize as summarize_profiles
from summarize_balance import html, summary


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'evidence'/'balance'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def compare_csv(path, expected):
    with path.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    if not expected or len(rows)!=len(expected):
        raise ValueError(f'incomplete file {path}')
    for actual, row in zip(rows, expected):
        if row.keys()!=actual.keys():
            raise ValueError(f'different fields in {path}')
        for key, value in row.items():
            if actual[key]==('' if value is None else str(value)):
                continue
            if not math.isclose(float(actual[key]), float(value), rel_tol=1e-9, abs_tol=1e-12):
                raise ValueError(f'different value in {path} at {key}')


def check_trials(folder, release):
    tuning = folder==DATA
    hot = {'small':62,'recheck':16}.get(folder.name,6)
    trial_path = folder/('tuning.jsonl' if tuning else 'trials.jsonl')
    expected, modes, sources, digests = [], {}, {}, {}
    for line in trial_path.read_text(encoding='utf8').splitlines():
        record = json.loads(line)
        row = summarize(record)
        case, mode = row['case'], row['mode']
        order = ''.join('A' if t['variant']=='baseline' else 'B' for t in record['trials'])
        if order!=('AB' if tuning else 'ABBA'):
            raise ValueError('unexpected trial order')
        if tuning:
            row.update(stage1_jobs=record['stage1_jobs'],stage3_jobs=record['stage3_jobs'])
        else:
            candidate = record['trials'][1]
            if (any(t['binary_sha256']!=release for t in record['trials'])
                    or row['baseline_stage3']!='static' or row['candidate_stage3'] not in ('sweep','balanced')
                    or row['baseline_hot_samples']!=hot or row['candidate_hot_samples']!=hot):
                raise ValueError('unexpected test binary or baseline')
            if mode in ('withU','noU'):
                digest = (record['input_sha256'],candidate['output_sha256']['sigma.bin'])
                if digests.setdefault(case,digest)!=digest:
                    raise ValueError('different inputs or singular values across output modes')
            if 'source_row' in record:
                sources[case] = record['source_row']
        expected.append(row)
        modes.setdefault(case,[]).append(row)
    compare_csv(folder/('tuning.csv' if tuning else 'summary.csv'),expected)
    if sources:
        compare_csv(folder/'gpu_vs_npu.csv',[gpu_row(source,modes[key]) for key,source in sources.items()])
    if len(expected)!={'balance':29,'mixed':20,'standalone':4,'gpu':24,'small':32,
                       'recheck':2*len(sources)}[folder.name]:
        raise ValueError('missing comparisons in '+str(folder))
    if not tuning:
        outputs = {'fp16','fp32'} if folder.name=='standalone' else {'withU','noU'}
        if any(len(items)!=2 or {r['mode'] for r in items}!=outputs for items in modes.values()):
            raise ValueError('incomplete comparison by mode in '+str(folder))
    if folder.name=='small':
        ids = {int(r['case_id']) for r in sources.values() if int(r['n'])<=32 and r['m']==r['n']}
        if ids!=set(range(2112,2338,15)):
            raise ValueError('missing single-pair comparison')
    if folder.name=='recheck':
        with (DATA/'full/gpu_vs_npu.csv').open(newline='') as f:
            tall=[r for r in csv.DictReader(f) if int(r['m'])>int(r['n'])]
        selected=set()
        for mode in ('withU','noU'):
            def loss(r):
                return float(r[f'npu_mixed_{mode}_ms'])-float(r[f'npu_static_{mode}_ms'])
            selected.update(r['case_id'] for r in sorted(tall,key=loss,reverse=True)[:4])
        if selected!={r['case_id'] for r in sources.values()}:
            raise ValueError('missing repeat of largest absolute differences on tall inputs')
    print(folder.name, len(expected), 'comparisons verified')


def check_profiles(binaries, extra=False, pilot=False, gpu=False):
    base = DATA/'order_pilot' if pilot else DATA
    path = base/('profiles_gpu' if gpu else 'profiles_extra' if extra else 'profiles')
    previous = {r['case']:r for r in read(ROOT/'evidence/skip_checks.json')['pairs'] if r['mode']=='mixed'}
    raw = base/('gpu' if gpu else 'mixed')/'trials.jsonl'
    pairs = {r['case']:r for r in map(json.loads,raw.read_text().splitlines()) if r['mode']=='withU'}
    cases = (('kappa1e4_1024','kappa1e4_2048','kappa1e4_3072') if extra else
             ('kappa1e4_4096','kappa1e8_8192'))
    if gpu:
        requested = {178,263,361,363,594,607}
        cases = [k for k,r in pairs.items() if int(r['source_row']['case_id']) in requested]
        if len(cases)!=len(requested):
            raise ValueError('missing benchmark cases for per-core profiling')
    for case in cases:
        for mode in ('static','auto' if extra or gpu else 'balanced'):
            for kind, name in (('msprof','jacobi_svd_main'), ('internal','jacobi_svd_main_diag')):
                cmd=read(path/case/mode/kind/'mixed/command.json')
                factors = pairs[case]['trials'][0]['output_sha256']
                if (cmd['input_sha256']!=pairs[case]['input_sha256'] or
                    any(cmd['output_sha256'][k]!=v for k,v in factors.items()) or
                    (not (extra or gpu) and (cmd['input_sha256']!=previous[case]['input_sha256'] or
                                             cmd['output_sha256']!=previous[case]['on']['factors'])) or
                    cmd['binary_sha256']!=binaries[name]):
                    raise ValueError('profile identity mismatch '+case)
    expected = 92 if gpu else 40 if extra else 26
    if len(list(path.rglob('OpBasicInfo.csv')))!=expected:
        raise ValueError('incomplete msprof captures')
    with tempfile.TemporaryDirectory() as tmp:
        summarize_profiles(path, Path(tmp))
        for key in ('balance','cores','lanes'):
            with (Path(tmp)/(key+'.csv')).open(newline='') as f:
                compare_csv(path/(key+'.csv'),list(csv.DictReader(f)))
        if not (extra or pilot or gpu):
            graph = Path(tmp)/'cube.svg'
            draw(path/'cores.csv',graph)
            if graph.read_bytes()!=(path/'cube.svg').read_bytes():
                raise ValueError('plot differs from current per-AIC measurements')
    if not (extra or pilot or gpu) and not ElementTree.parse(path/'cube.svg').getroot().tag.endswith('svg'):
        raise ValueError('invalid chart')
    print(expected,'kernel captures and matching diagnostic records verified')


def check_coverage():
    with (DATA/'coverage.csv').open(newline='') as f:
        rows=list(csv.DictReader(f))
    for precision in ('fp16','fp32'):
        selected = [r for r in rows if r['precision']==precision]
        if (len(selected)!=36 or len({r['cols'] for r in selected})!=36 or
                sum(int(r['case_count']) for r in selected)!=2128):
            raise ValueError('incomplete shape coverage')
        for r in selected:
            jobs, rounds = int(r['jobs']), int(r['rounds'])
            if r['auto_schedule']!=('balanced' if jobs>(20 if precision=='fp16' else 32) else 'sweep'):
                raise ValueError('wrong automatic schedule')
            if jobs!=(int(r['cols'])+2*int(r['block'])-1)//(2*int(r['block'])) or rounds!=2*jobs-1:
                raise ValueError('incorrect block count')
            for mode in ('static','auto'):
                balanced = mode=='auto' and r['auto_schedule']=='balanced'
                tasks = jobs*rounds if balanced else jobs
                for actor, count in [('aic',20),('aiv',40)]:
                    factor = 1 if balanced else rounds
                    lo, hi = tasks//count*factor, ((tasks+count-1)//count)*factor
                    if int(r[f'{mode}_{actor}_min'])!=lo or int(r[f'{mode}_{actor}_max'])!=hi:
                        raise ValueError('incorrect candidate counts')
    print('36 distinct column counts, both stages and 2128 batch=1 cases verified')


def check_enumeration():
    pilot=DATA/'order_pilot'
    snapshot=read(pilot/'source.json')
    # The historical source is frozen separately from the experimental
    # pairing in the development tree. Verify the original hash unchanged.
    frozen=ROOT/'evidence/aspect/baseline/core_local_schedule.hpp'
    if snapshot['file']!='src/core_local_schedule.hpp' or sha(frozen)!=snapshot['release_sha256']:
        raise ValueError('pair permutation source has changed')
    for name in ('mixed','standalone'):
        check_trials(pilot/name,snapshot['binaries']['jacobi_svd_main'])
    check_profiles(snapshot['binaries'],pilot=True)


def check_full(binaries):
    folder=DATA/'full'
    current=read(folder/'manifest.json')
    prior=read(folder/'previous_manifest.json')
    if (current['worker']!=binaries['worker'] or current['generator']!=prior['generator'] or
            current['table']!=read(DATA/'environment.json')['source_table_sha256']):
        raise ValueError('unexpected resident worker or generator')
    for name, key in [('gen_matrix_batch.py','generator'), ('svd_cases_filled.csv','table')]:
        source = ROOT/'bench'/name
        if source.is_file() and sha(source)!=current[key]:
            raise ValueError('different benchmark input '+name)
    for key, script in [('driver','benchmark_balance_full'), ('measurement','benchmark_balance'),
                        ('table_script','balance_table'),('guard','balance_guard')]:
        if sha(ROOT/'tests'/(script+'.py'))!=current[key]:
            raise ValueError('inconsistent benchmark source '+script)
    trials=list(read_records(folder/'trials.jsonl.gz'))
    jobs=[tuple(int(t['source_row'][k]) for k in ('case_id','m','n','cond_exp','seed')) for t in trials]
    if len(jobs)!=2128 or prior['inputs']!=hashlib.sha256(str(jobs).encode()).hexdigest():
        raise ValueError('different input case list')
    original = ROOT/'bench/svd_cases_filled.csv'
    if original.is_file():
        with original.open(encoding='utf-8-sig',newline='') as f:
            selected=[r for r in csv.DictReader(f) if int(r['batch'])==1]
        if selected!=[r['source_row'] for r in trials]:
            raise ValueError('source GPU values or row order differ')
    accepted = sum(len(t['ms'])-1 for r in trials for mode in ('withU','noU') for t in r[mode])
    if accepted!=29856:
        raise ValueError('unexpected number of hot runs')
    with (DATA/'coverage.csv').open(newline='') as f:
        for item in csv.DictReader(f):
            block = 'seed_block' if item['precision']=='fp16' else 'finish_block'
            active = [r for r in trials if r['source_row']['n']==item['cols']]
            if len(active)!=int(item['case_count']) or any(r[block]!=int(item['block']) for r in active):
                raise ValueError('measured block policy differs from C++ coverage')
    compare_csv(folder/'gpu_vs_npu.csv',list(table(trials,current['worker'],folder/'previous.jsonl.gz')))
    compare_csv(folder/'summary.csv',list(summary(folder)))
    if (ROOT/'docs/balance-report.html').read_text(encoding='utf8')!=html(DATA):
        raise ValueError('stale HTML report')
    records={int(t['source_row']['case_id']):t for t in trials}
    for name in ('gpu','small','recheck'):
        for trial in map(json.loads,(DATA/name/'trials.jsonl').read_text().splitlines()):
            full=records[int(trial['source_row']['case_id'])]
            if (trial['source_row']!=full['source_row'] or trial['input_sha256']!=full['input_sha256'] or
                    trial['generator_sha256']!=current['generator'] or
                    trial['trials'][0]['output_sha256']!=full[trial['mode']][0]['output_sha256']):
                raise ValueError('different CLI and worker results '+trial['case'])
    print('2128 inputs, both output modes, static and auto, and historical results verified')


def check_queues(path, labels, release, baseline):
    checks=read(path)
    if (checks['binary_sha256']!=release or checks['baseline_sha256']!=baseline
            or checks['repeat']!=3 or [r['label'] for r in checks['cases']]!=labels):
        raise ValueError('incomplete queue tests '+str(path))
    outputs=0
    for test in checks['cases']:
        label=test['label']
        for key in ('sha256','sweeps','converged'):
            if not test['baseline'][key]==test['forced'][key]==test['auto'][key]:
                raise ValueError('queue test mismatch '+label)
        fallback=label in ('serial','split','accumulated')
        if (test['forced']['finish']!=('static' if fallback else 'balanced')
                or (fallback and test['auto']['finish']!='static')
                or not (test['auto']['converged'] or '--fixed-sweeps' in test['args'])):
            raise ValueError('invalid queue selection or convergence '+label)
        outputs+=len(test['baseline']['sha256'])
    print(path.name,len(labels),'queue tests and',outputs,'output files verified')


def check_builds(binaries):
    rebuild=(DATA/'rebuild.txt').read_text()
    if (rebuild.count('cmp passed  ')!=4 or any(rebuild.count(h)<2 for h in binaries.values())):
        raise ValueError('independent builds do not match')
    sanitizers=(DATA/'sanitizers.txt').read_text().splitlines()
    for name in ('schedule','pair_pipeline'):
        if name+'_sanitizers_ok' not in sanitizers:
            raise ValueError('missing sanitizer result for '+name)
    for name in ('release','diagnostic','unfused'):
        if '100% tests passed, 0 tests failed out of 10' not in (DATA/(name+'_ctest.txt')).read_text():
            raise ValueError('incomplete host tests for '+name)
    print('rebuilds, sanitizers and host test logs verified')


def main():
    binaries = read(ROOT/'SOURCE_MANIFEST.json')['balance_binaries_sha256']
    release = binaries['jacobi_svd_main']
    check_coverage()
    check_enumeration()
    for folder in (DATA,DATA/'mixed',DATA/'standalone',DATA/'gpu',DATA/'small',DATA/'recheck'):
        check_trials(folder, release)
    env=read(DATA/'environment.json')
    check_queues(DATA/'checks.json',[r[0] for r in CASES],release,env['previous_cli_sha256'])
    unfused=env['unfused_cli_sha256']
    check_queues(DATA/'unfused_checks.json',['batch_q','batch_refine','no_vectors','u_vt'],
                 unfused,unfused)
    for name, count in [('device',36),('batch',4)]:
        result=read(DATA/(name+'_checks.json'))
        if (result['binary_sha256']!=release or len(result['runs'])!=count or
                any(r.get('status','passed')!='passed' for r in result['runs'])):
            raise ValueError('device test mismatch '+name)
    legacy=read(DATA/'legacy_checks.json')
    if len(legacy)!=14 or any(r['status']!='passed' for r in legacy):
        raise ValueError('incomplete legacy regression')
    check_builds(binaries)
    check_profiles(binaries)
    check_profiles(binaries,extra=True)
    check_profiles(binaries,gpu=True)
    check_full(binaries)


if __name__=='__main__':
    main()
