#!/usr/bin/env python3
"""Offline consistency checks for the delivered 910B3 measurements (no NPU required)."""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median
from collections import Counter, defaultdict
import xml.etree.ElementTree as et

HERE = Path(__file__).resolve().parents[1]
DATA = HERE/'evidence'
FLOAT_DIGITS = 10
NORMS = ('rel_s', 'recon', 'orth_u', 'orth_v', 'qa_b_rot')
MAIN = {f'{kind}_{n}' for n in [1024,4096,8192] for kind in
        ['kappa1e4','kappa1e6','kappa1e8','clustered']}
FIXED = {case for case in MAIN if case.startswith(('kappa1e4_', 'kappa1e8_'))}
STRICT = {case for case in FIXED if not case.endswith('_8192')}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def rows(path):
    with path.open(newline='',encoding='utf-8') as fp:
        return list(csv.DictReader(fp))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def solver(mode):
    return ('qns' if mode.startswith('qns') else
            'vlow' if mode.startswith(('original','vlow')) else 'binary')


def verify_package():
    mf = read(HERE/'SOURCE_MANIFEST.json')
    for name, value in mf['files_sha256'].items():
        p = (HERE/name).resolve()
        assert HERE in p.parents and digest(p)==value, name
    # The original performance logs retain the hashes of their own binaries.
    # A checked-out load-balanced package can also contain its current build.
    binaries = {**mf['server_binaries_sha256'], **mf.get('balance_binaries_sha256', {})}
    for name, value in binaries.items():
        code = HERE/'bin'/name
        if code.is_file():
            assert digest(code)==value, name
    print(len(mf['files_sha256']), 'SHA-256 checks on source and evidence passed')
    rebuild=(DATA/'rebuild.txt').read_text(encoding='utf-8')
    assert rebuild.count('cmp passed  ')==6
    assert rebuild.count('100% tests passed, 0 tests failed out of 9')==4
    assert all(h in rebuild for h in mf['server_binaries_sha256'].values())
    return mf['server_binaries_sha256']


def campaign(path, expected, fp32_tol, digits=7, cap=100):
    manifest = read(path/'manifest.json')
    table = rows(path/'summary.csv')
    assert len(table)==len(expected)==len(list((path/'raw').glob('*/*.json')))
    assert {(r['case'],r['mode']) for r in table}==expected
    raw = {}
    for row in table:
        case, mode = row['case'], row['mode']
        source = read(path/'raw'/case/(mode+'.json'))
        r, j = source['record'],source['metrics']
        for key, value in row.items():
            assert value==('' if r.get(key) is None else str(r[key])), (case,mode,key)
        for key,value in manifest['inputs'][case].items():
            assert r[key]==value, (case,key)
        assert r['binary_sha256']==manifest['binaries'][solver(mode)]
        assert r['validator_sha256']==digest(HERE/'tests'/'validate_mixed.py')
        cmd=r['cmd']
        assert cmd[1:6]==['1',str(r['n']),str(r['n']),'1','40']
        assert cmd[6]==('8' if mode.endswith('_fixed') else str(cap))
        assert '--compute-u' in cmd and cmd[cmd.index('--repeat')+1]=='4'
        if cmd[cmd.index('--precision')+1]!='fp16':
            assert float(cmd[cmd.index('--tol')+1])==fp32_tol
        elif '--fp16-tol' in cmd:
            assert float(cmd[cmd.index('--fp16-tol')+1])==0.001
        times=r['stream_ms']
        assert j['stream_ms']==times and all(math.isfinite(t) and t>0 for t in times)
        hot=times[1:]
        for field,fn in [('warm_ms',mean),('median_ms',median),('min_ms',min),('max_ms',max)]:
            assert r[field]==(fn(hot) if hot else None), (case,mode,field)
        assert r['cold_ms']==times[0]
        if mode.endswith('_fixed'):
            assert r['status']=='fixed' and r['sweeps']==8 and len(times)==4
        elif r['status'] in ('passed','fp16_converged'):
            assert r['returncode']==0 and j['converged'] and len(times)==4
            assert all(run['stage3_converged'] for run in j.get('runs',[]))
            if r['status']=='passed':
                assert all(0<=r[key]<1e-5 for key in NORMS)
            else:
                assert mode in ('fp16','original16')
        elif r['status']=='not_converged':
            assert not r['converged'] and r['sweeps']==cap
        else:
            assert r['status'] in ('tail_accuracy_failed','accuracy_failed')
        if mode=='mixed':
            assert j['accurate_tail'] and j['refresh_digits']==digits and r['low_sweeps']==1
            if r['status']=='passed':
                assert r['max_relative_s']<1e-5
            for t,item in zip(times,j['runs']):
                blocks = ('stage1_qr1_ms','stage1_seed_ms','stage2_ms',
                          'stage3_fp32_ms','stage3_finalize_ms')
                assert math.isclose(sum(item[k] for k in blocks),t,rel_tol=2e-6,abs_tol=0.003)
                assert item['stage2_ms']>item['refresh_ms']>0
        if mode=='mixed_fast':
            assert not j['accurate_tail'] and '--no-refresh' in cmd
        raw[case,mode]=r
    for s in rows(path/'speedups.csv'):
        a,b = (raw[s['case'],s[key]] for key in ('baseline','mode'))
        ok = a['status']==b['status'] and a['status'] in ('passed','fixed','fp16_converged')
        assert bool(s['speedup'])==ok
        if ok:
            assert float(s['speedup'])==a['warm_ms']/b['warm_ms']
    print(path.name,len(table),'records',dict(Counter(r['status'] for r in table)))
    return manifest


def verify_pipe_rows(directory, summary):
    entries=rows(directory/'PipeUtilization.csv')
    assert len(entries)==60
    assert {(int(r['block_id']),r['sub_block_id']) for r in entries}=={
        (i,lane) for i in range(20) for lane in ('cube0','vector0','vector1')}
    cycles=[int(r['aic_total_cycles' if r['sub_block_id']=='cube0' else 'aiv_total_cycles'])
            for r in entries]
    assert max(cycles)==int(summary['max_actor_cycles'])
    for field, expected in summary.items():
        if not field.endswith(('_ratio','_time(us)')):
            continue
        values=[float(r[field]) for r in entries if r[field] not in ('NA','N/A','')]
        assert len(values)==(20 if field.startswith('aic_') else 40)
        if max(cycles)>=2**32 and field not in ('aic_time(us)','aiv_time(us)'):
            assert not expected
        else:
            assert float(expected)==mean(values), (directory,field)


def verify_cycle_rows(path,sweeps,counters):
    # Match every fraction with the actual sum of its endpoint cycles.
    mode=path.parent.name
    stage=('fp16_seed' if path.name=='stage1_profile.csv' else
           'fp32_finish' if mode=='mixed' else mode)
    stage_record,=[r for r in counters if (r['mode'],r['stage'])==(mode,stage)]
    by_sweep=defaultdict(list)
    raw=rows(path)
    for r in raw:
        assert r['format_version']=='1'
        by_sweep[int(r['sweep'])].append(r)
    per_sweep=[r for r in sweeps if (r['mode'],r['stage'])==(mode,stage)]
    assert len(by_sweep)==len(per_sweep)
    assert {int(r['sweep']) for r in per_sweep}==set(by_sweep)
    for record in [stage_record,*per_sweep]:
        data=raw if record is stage_record else by_sweep[int(record['sweep'])]
        for actor,count in [('aic',20),('aiv',40)]:
            part=[r for r in data if r['actor']==actor]
            total=sum(int(r[actor+'_total_cycles']) for r in part)
            assert total>0
            if record is stage_record:
                assert int(record[actor+'_total_cycles'])==total
                assert int(record[actor+'_actors'])==count
                assert int(record[actor+'_sweeps'])==len(per_sweep)
            for key,value in record.items():
                if not key.startswith(actor+'_'):
                    continue
                if key.endswith('_fraction'):
                    field=key.removesuffix('_fraction')+'_cycles'
                    assert float(value)==sum(int(r[field]) for r in part)/total
                elif record is not stage_record:
                    assert int(value)==sum(int(r[key]) for r in part)


def verify_profiles(manifest, bins):
    for size, key in [(4096,'kappa1e4_4096'),(8192,'kappa1e8_8192')]:
        d = DATA/'profiles'/str(size)
        pipes, sweeps = rows(d/'pipe_summary.csv'),rows(d/'sweeps.csv')
        assert len(pipes)==13
        assert len(list((d/'msprof').rglob('OpBasicInfo.csv')))==len(pipes)
        for p in pipes:
            op=d/'msprof'/p['mode']/f"{int(p['index']):02d}"
            info,=rows(op/'OpBasicInfo.csv')
            assert float(p['duration_us'])==float(info['Task Duration(us)'])
            assert (info['Block Dim'],info['Mix Block Dim'],info['Device Id'])==('20','40','1')
            assert (p['use_pipe_ratios']=='True')==(int(p['max_actor_cycles'])<2**32)
            assert bool(p['aic_cube_ratio'])==(p['use_pipe_ratios']=='True')
            verify_pipe_rows(op,p)
        for f in d.glob('*/*/command.json'):
            j=read(f)
            assert j['input_sha256']==manifest['inputs'][key]['input_sha256']
            old=f.parent.name.startswith('base')
            if f.parent.parent.name=='msprof':
                assert j['cmd'][:2]==['msprof','op']
                assert j['binary_sha256']==manifest['binaries']['vlow' if old else 'binary']
            elif not old:
                assert j['binary_sha256']==bins['jacobi_svd_main_diag']
        total=0
        counters=rows(d/'counter_summary.csv')
        for f in (d/'internal').glob('*/stage?_profile.csv'):
            verify_cycle_rows(f,sweeps,counters)
            actors=defaultdict(list)
            for r in rows(f):
                actors[r['rep'],r['sweep']].append((r['actor'],int(r['index'])))
            required=[(actor,i) for actor,n in [('aic',20),('aiv',40)] for i in range(n)]
            assert all(sorted(a)==required for a in actors.values())
            total+=len(actors)
        assert total==len(sweeps)
        print(size,len(pipes),'msprof op kernels and',total,'complete sets of 60 actors')
    d=DATA/'pipeline-4096'
    assert read(d/'command.json')['binary_sha256']==bins['jacobi_svd_main']
    assert read(d/'metrics.json')['converged']
    kernels=rows(d/'ops.csv')
    for r in kernels:
        info,=rows(d/'raw'/r['record']/'OpBasicInfo.csv')
        assert r['op']==info['Op Name'] and float(r['duration_us'])==float(info['Task Duration(us)'])
    assert len(kernels)==len({r['record'] for r in kernels})==39
    assert sum(r['op'].startswith('QuantBatchMatmulV3') for r in kernels)==7
    assert sum(r['op'].startswith('MatMulV3') for r in kernels)==13
    print('full pipeline', len(kernels), 'kernel records')


def verify_extra(mf,bins):
    from compare_paths import build
    fields,table=build(DATA/'campaign',DATA/'float')
    written=rows(DATA/'comparisons.csv')
    assert len(written)==len(table)==24
    assert [list(r) for r in written]==[fields]*24
    for a,b in zip(written,table):
        assert all(a[k]==str(b.get(k,'')) for k in fields)
    assert sum(bool(r['original16_over_fp16']) for r in written)==3
    assert all(r['fp16_status']=='fp16_converged' for r in written)
    assert all(r['mixed_status']=='passed' for r in written)
    assert sum(float(r['fp32_over_mixed'])>1 for r in written)==23
    strict=rows(DATA/'strict'/'summary.csv')
    assert all(r['status']==('passed' if r['n']=='1024' else 'not_converged') for r in strict)
    for folder,cases,kinds,digits in [
        ('block32',{c for c in FIXED if c.endswith('_8192')},['fp16','fp16_fixed'],7),
        ('float',MAIN,['mixed'],FLOAT_DIGITS)]:
        section=DATA/folder
        alt=campaign(section,{(c,k) for c in cases for k in kinds},2.5*2**-23,digits)
        assert all(mf['inputs'][c]==v for c,v in alt['inputs'].items())
        name='jacobi_svd_main_float' if folder=='float' else 'jacobi_svd_main'
        assert alt['binaries']['binary']==bins[name]
        for case in cases:
            for kind in kinds:
                artifact=read(section/'raw'/case/(kind+'.json'))
                meta,row=artifact['metrics'],artifact['record']
                if folder=='block32':
                    assert meta['block']==32 and meta['fp16_block_scaled']
                    assert row['driver_sha256']==digest(HERE/'tests/benchmark_blocks.py')
                else:
                    assert row['status']=='passed'
                    assert row['driver_sha256']==digest(HERE/'tests/benchmark_fast.py')
    for folder in [DATA,DATA/'float']:
        records=rows(folder/'refresh_probe.csv')
        assert len(records)==8
        keys={(int(r['rows']),int(r['cols']),int(r['cancellation']),int(r['rep'])) for r in records}
        assert keys=={(m,n,c,rep) for m,n,c in
                     [(127,63,0),(256,128,0),(1024,128,1),(8192,64,1)] for rep in (0,1)}
        for r in records:
            cancel=int(r['cancellation'])
            assert 0<=float(r['relative_frobenius'])<=(1e-4 if cancel else 3e-7)
            assert 0<=float(r['max_absolute'])<=(5e-11 if cancel else 5e-7)
    # A negative control must remain visible, even if the subsequent port passes.
    negative=rows(DATA/'float/rejected_half_probe.csv')
    assert float(negative[-1]['relative_frobenius'])>1e-4
    diag=rows(DATA/'float/mm_diagnostic.csv')
    assert len(diag)==36
    assert all(int(r['wrong'])==0 for r in diag if r['f16']=='0')
    assert any(int(r['wrong'])>0 for r in diag if r['f16']=='1')
    tests=read(DATA/'float/device_checks.json')
    assert tests['binary_sha256']==bins['jacobi_svd_main_float']
    assert len(tests['runs'])==15 and tests['projection_digits']==FLOAT_DIGITS
    assert all(r['status']=='passed' for r in tests['runs'])
    experiments=read(DATA/'rotation_ablation.json')
    groups={}
    for r in experiments['records']:
        ref=mf['inputs'][r['case']]
        assert all(r[k]==ref[k] for k in ['input_sha256','ref_sha256'])
        if r['tag'] in ('release','b-compact'):
            assert len(r['factors'])==5 and mean(r['stream_ms'][1:])==r['ms']
            groups[r['case'],r['mode'],r['tag']]=r['factors']
    assert len(groups)==16
    assert sum(len(g) for (c,m,t),g in groups.items() if t=='release')==experiments['sha256_checks']==40
    assert all(g==groups[c,m,'b-compact'] for (c,m,t),g in groups.items() if t=='release')
    by_input=defaultdict(list)
    for r in read(DATA/'process.json'):
        by_input[r['case']].append((r['index'],r['mode']))
        assert r['cmd'][r['cmd'].index('--repeat')+1]=='1'
        assert r['rel_s']<1e-5 and (r['mode']!='mixed' or r['max_relative_s']<1e-5)
    assert set(by_input)=={f'kappa1e8_{n}' for n in (1024,4096,8192)}
    pattern=[(i,m) for i in range(4) for m in
             (['original','mixed'] if i%2==0 else ['mixed','original'])]
    assert all(v==pattern for v in by_input.values())
    profiles=DATA/'profiles'
    assert et.parse(profiles/'breakdown.svg').getroot().tag.endswith('svg')
    short=rows(profiles/'observed.csv')
    assert len(short)==8
    ratios=['aic_cube','aic_mte1','aic_mte2','aic_fixpipe','aiv_vec']
    for r in short:
        f=profiles/r['case'].rsplit('_',1)[1]/'pipe_summary.csv'
        full,=[x for x in rows(f) if x['stage']==r['stage']]
        assert math.isclose(float(full['duration_us'])/1000,float(r['task_ms']),abs_tol=.0051)
        for k in ratios:
            assert math.isclose(float(full[k+'_ratio'])*100,float(r[k+'_percent']),abs_tol=.051)
    print('Verified both projection paths, paired timing, factors and profiler extracts.')


def verify_controls(mf,bins):
    # Both pre-existing source trees were identified entirely by hashes.
    baselines=read(DATA/'baseline_sources.json')
    assert len(baselines['paco-mixed-vlow'])==76
    assert len(baselines['paco-mixed-q-ns'])==78
    for entries in baselines.values():
        assert 'CMakeLists.txt' in entries
        assert all(len(h)==64 and int(h,16)>=0 for h in entries.values())
    other=read(DATA/'strict/other_blocks.json')
    expected={(c,b,m) for c in STRICT if c.endswith('4096') for b in (16,64)
              for m in ('fp32','mixed')}
    assert len(other)==len(expected)==8
    assert {(r['case'],r['block'],r['mode']) for r in other}==expected
    for r in other:
        j=r['metrics']
        assert r['binary_sha256']==bins['jacobi_svd_main']
        assert r['input_sha256']==mf['inputs'][r['case']]['input_sha256']
        assert float(r['cmd'][r['cmd'].index('--tol')+1])==2**-23
        assert not j['converged'] and j['runs'][-1]['stage3_sweeps']==100
    early=read(DATA/'early_fp16.json')['runs']
    assert len(early)==6
    for r in early:
        assert r['sha']!=bins['jacobi_svd_main']
        assert r['input_sha256']==mf['inputs'][r['case']]['input_sha256']
        assert r['ms']==mean(r['data']['stream_ms'][1:])
    d=DATA/'float/pipeline-4096'
    record=read(d/'command.json')
    assert record['cmd'][:2]==['msprof','op']
    assert record['binary_sha256']==bins['jacobi_svd_main_float']
    assert record['input_sha256']==mf['inputs']['kappa1e8_4096']['input_sha256']
    j=read(d/'metrics.json')
    assert j['converged'] and j['refresh_digits']==FLOAT_DIGITS
    kernels=rows(d/'ops.csv')
    assert len({r['record'] for r in kernels})==len(kernels)
    for r in kernels:
        op=d/'raw'/r['record']
        info,=rows(op/'OpBasicInfo.csv')
        assert r['op']==info['Op Name'] and float(r['duration_us'])==float(info['Task Duration(us)'])
    assert sum(r['op'].startswith('mp_projection') for r in kernels)==FLOAT_DIGITS+2
    assert sum(r['op'].startswith('blocked_jacobi_fused') for r in kernels)==7
    assert len(kernels)==45 and sum(r['op'].startswith('MatMulV3') for r in kernels)==23
    assert not any('quant' in r['op'].lower() for r in kernels)
    print('Verified input source manifests, fixed block trials and',len(kernels),'floating pipeline launches.')


def verify_skipping(mf,bins):
    report=read(DATA/'skip_checks.json')
    assert report['binary_sha256']==bins['jacobi_svd_main']
    assert report['driver_sha256']==digest(HERE/'tests/benchmark_skip.py')
    assert report['validator_sha256']==digest(HERE/'tests/validate_mixed.py')
    pairs=report['pairs']
    assert len(pairs)==12
    assert {(r['case'],r['mode']) for r in pairs}=={(c,m) for c in FIXED for m in ('mixed','fp32')}
    same=0
    for r in pairs:
        assert all(r[k]==v for k,v in mf['inputs'][r['case']].items())
        for flag in ('off','on'):
            j=r[flag]['metrics']
            assert j['skip_unchanged_pairs']==r[flag]['enabled']==(flag=='on')
            assert j['converged'] and len(j['stream_ms'])==4
            assert all(q['stage3_converged'] for q in j['runs'])
            assert r[flag]['warm_ms']==mean(j['stream_ms'][1:])
            assert all(r[flag]['accuracy'][k]<1e-5 for k in NORMS)
            if r['mode']=='mixed':
                assert r[flag]['accuracy']['max_relative_s']<1e-5
            assert len(r[flag]['factors'])==5
        eq=r['off']['factors']==r['on']['factors']
        assert r['same_outputs']==eq
        assert r['off_over_on']==r['off']['warm_ms']/r['on']['warm_ms']
        same+=int(eq)
    assert same==len(pairs)
    print('Pair elision: all five files bit-identical for',same,'of',len(pairs),'pairs.')


def main():
    if not __debug__:
        raise ValueError('run without -O')
    bins=verify_package()
    audited={r['case']:r for r in read(DATA/'reference_audit.json')}
    assert len(audited)==24 and sum('gesvd_max_relative' in r for r in audited.values())==5
    case_modes={(c,k) for c in audited for k in
                ['original','original16','fp32','fp16','mixed','mixed_fast']}
    case_modes.update((c,k) for c in MAIN for k in ['qns_single','qns','vlow16','vlow','fp32_iter'])
    case_modes.update((c,k) for c in FIXED for k in
                      ['original_fixed','fp32_fixed','original16_fixed','fp16_fixed','plain16_fixed'])
    case_modes.update((c,'seedless') for c in STRICT)
    mf=campaign(DATA/'campaign',case_modes,2.5*2**-23)
    assert mf['binaries']['binary']==bins['jacobi_svd_main']
    generated=read(DATA/'regenerated_inputs.json')
    assert len(generated)==len(audited)
    assert {r['case'] for r in generated}==set(mf['inputs'])
    for item in generated:
        inp=mf['inputs'][item['case']]
        assert item['n']==inp['n'] and item['equal'] and item['regenerated']==inp['input_sha256']
    print(len(generated),'independently regenerated input digests match the campaign.')
    for case,entry in mf['inputs'].items():
        assert all(audited[case][k]==v for k,v in entry.items())
    alternate=campaign(DATA/'strict',{(c,k) for c in STRICT for k in ['original','fp32','mixed']},2**-23)
    assert all(mf['inputs'][c]==v for c,v in alternate['inputs'].items())
    ext=campaign(DATA/'extended',{(c,m) for c in MAIN for m in ('original','fp32','mixed')},2**-23)
    assert ext['binaries']['binary']==bins['jacobi_svd_main_strict']
    assert ext['binaries']['vlow']==mf['binaries']['vlow']
    assert ext['inputs']=={c:mf['inputs'][c] for c in MAIN}
    for c in STRICT:
        file=Path('raw')/c/'original.json'
        assert read(DATA/'strict'/file)==read(DATA/'extended'/file)
    strict_rows=rows(DATA/'extended/summary.csv')
    assert Counter(r['mode'] for r in strict_rows if r['status']=='passed')=={
        'original':4,'mixed':11,'fp32':11}
    assert all(r['status']=='passed' or r['case']=='clustered_8192'
               for r in strict_rows if r['mode']!='original')
    variant=read(DATA/'extended/broad_variant.json')
    # Recreate the archived 32/128 trial with its exact compiler input.
    # The current header is checked independently by verify_package().
    header=HERE/'evidence/aspect/baseline/gram_refinement_options.hpp'
    assert digest(header)==variant['baseline_header']
    before,after=variant['replacement']
    assert (before,after)==('kGramCandidateLimit = 32;','kGramCandidateLimit = 128;')
    trial=header.read_bytes().replace(before.encode(),after.encode())
    assert hashlib.sha256(trial).hexdigest()==variant['trial_header']
    for kind,cap in [('narrow',100),('broad',100),('cap200',200)]:
        folder=DATA/'extended'/kind
        modes=['mixed'] if cap==200 else ['fp32','mixed']
        probe=campaign(folder,{('clustered_8192',m) for m in modes},2**-23,cap=cap)
        assert probe['inputs']=={'clustered_8192':mf['inputs']['clustered_8192']}
        assert probe['binaries']['binary']==(variant['trial_binary'] if kind=='broad'
                                              else bins['jacobi_svd_main_strict'])
        for mode in modes:
            j=read(folder/'raw/clustered_8192'/(mode+'.json'))['metrics']
            assert j['stage3_block' if mode=='mixed' else 'block']==(32 if kind=='narrow' else 64)
    verify_profiles(mf,bins)
    wall=read(DATA/'process.json')
    assert len(wall)==24
    for r in wall:
        assert r['binary_sha256']==mf['binaries'][solver(r['mode'])]
        assert r['input_sha256']==mf['inputs'][r['case']]['input_sha256']
        assert r['process_ms']>=r['stream_ms']>0
    shape=read(DATA/'shapes'/'raw.json')
    assert len(shape)==len(rows(DATA/'shapes'/'summary.csv'))==21
    for r in shape:
        assert r['binary_sha256']==mf['binaries'][solver(r['mode'])]
    for name,n in [('device',36),('batch',4)]:
        j=read(DATA/(name+'_checks.json'))
        assert j['binary_sha256']==bins['jacobi_svd_main'] and len(j['runs'])==n
        assert all(item.get('status','passed')=='passed' for item in j['runs'])
    legacy=read(DATA/'legacy_checks.json')
    assert len(legacy)==14 and all(item['status']=='passed' for item in legacy)
    assert len(rows(DATA/'refresh_probe.csv'))==8
    assert et.parse(DATA/'campaign'/'overview.svg').getroot().tag.endswith('svg')
    verify_extra(mf,bins)
    verify_controls(mf,bins)
    verify_skipping(mf,bins)
    print('Verified references, process timings, shapes, regression checks and chart.')


if __name__=='__main__':
    main()
