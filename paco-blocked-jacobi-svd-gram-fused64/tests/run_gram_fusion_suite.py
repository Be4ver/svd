#!/usr/bin/env python3
"""Native Gram fusion fixtures, regressions, unchanged-result ABBA and diagnostics."""
import argparse
import json
from pathlib import Path
import subprocess

from verify_shape_support import sha256


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',type=int,default=1)
    p.add_argument('--resume',action='store_true',help='reuse only complete same-binary benchmark evidence')
    p.add_argument('--stage',choices=['functional','benchmark','original','full','profile','all'],default='all')
    a=p.parse_args()
    r=Path(__file__).resolve().parents[1]
    old=r.parent/'paco-blocked-jacobi-svd-baseline-refined'
    original=r.parent/'paco-blocked-jacobi-svd'
    static=r.parent/'paco-blocked-jacobi-svd-static'
    out=r/'artifacts/gram-fusion-20261129';out.mkdir(parents=True,exist_ok=True)
    commands_path=out/'commands.json'
    commands=json.loads(commands_path.read_text()) if commands_path.exists() else []
    exe=r/'build-fused/jacobi_svd_main'
    legacy=old/'build-refined-allblocks/jacobi_svd_main'
    assert sha256(legacy)=='c45d7510b986dced07bc5e675e3209c50cd77d5099529dc3967ac81b1443a56f'
    assert sha256(original/'build-rectangular-qr/jacobi_svd_main')=='7b7f80a49b1c6105bf552af589331b191f91a98e46cd4e6e076e3d3173f33781'

    def run(label,cmd):
        commands.append(dict(label=label,command=[str(c) for c in cmd]))
        commands_path.write_text(json.dumps(commands,indent=2)+'\n')
        print('starting '+label,flush=True)
        with (r/'logs'/('fusion-'+label+'.log')).open('w') as log:
            subprocess.run(cmd,cwd=r,stdout=log,stderr=subprocess.STDOUT,check=True)
        print('passed '+label,flush=True)

    if a.stage in ('functional','all'):
        fixture=out/'fixture-bin';fixture.mkdir(parents=True,exist_ok=True)
        run('prepare-fixture',['python3','tests/prepare_native_baseline_fixture.py','--source',str(r),'--output',str(fixture/'main.cpp')])
        cann='/usr/local/Ascend/ascend-toolkit/latest'
        cmd=['g++','-O3','-DNDEBUG','-std=c++17',str(fixture/'main.cpp'),'-I'+str(r),'-I'+cann+'/include',
             '-I'+str(r/'build-fused/include/blocked_fused'),str(r/'build-fused/lib/libblocked_fused.a'),'-L'+cann+'/lib64']
        cmd+=['-l'+v for v in ['ascendcl','runtime','register','error_manager','profapi','ge_common_base','ascendalog','mmpa','dl','ascend_dump','c_sec']]
        cmd+=['-o',str(fixture/'fused')];run('build-fixture',cmd)
        panel=static/'artifacts/order-root-cause/baseline-last-active-analysis.panel.npy'
        for b in (16,32,64):
            cases=[('inactive',[]),('active',['--correlation','1.3'])]
            if b!=64:
                cases += [('short-active',['--columns','512','--correlation','1.3']),('tail-active',['--columns','513','--correlation','1.3']),
                    ('last-inactive',['--pivot-row',str(b-1),'--pivot-column',str(b-1)]),
                    ('last-active',['--pivot-row',str(b-1),'--pivot-column',str(b-1),'--correlation','1.3'])]
            else:cases+=[('tail-active',['--columns','7169','--correlation','1.3'])]
            for label,extra in cases:
                run(f'fixture-b{b}-{label}',['python3','tests/check_native_baseline_fixture.py','--original',
                    str(old/'artifacts/allblocks-refinement-20261129/fixture-bin/original'),'--refined',str(fixture/'fused'),
                    '--panel',str(panel),'--artifacts',str(out/f'fixture-b{b}-{label}'),'--device',str(a.device),'--block',str(b),*extra])
        for b in (16,32):
            run(f'regression-b{b}',['python3','tests/run_refinement_regression.py','--exe',str(exe),'--artifacts',str(out/f'regression-b{b}'),
                '--device',str(a.device),'--block',str(b)])
            new=json.loads((out/f'regression-b{b}/results.json').read_text())
            previous=json.loads((old/f'artifacts/allblocks-refinement-20261129/regression-b{b}/results.json').read_text())
            for c,d in zip(new['cases'],previous['cases']):
                assert c['input_sha256']==d['input_sha256'] and c['case']==d['case']
                for x,y in zip(c['runs'],d['runs']):
                    assert x['output_sha256']==y['output_sha256'] and x['sweeps']==y['sweeps'],(b,c['case'],'changed result')
            print(f'bitwise-identical regression b{b}',flush=True)
    if a.stage in ('benchmark','all'):
        for b in (16,32):
            command=['python3','tests/benchmark_refined_sizes.py','--baseline',str(legacy),'--candidate',str(exe),
                '--source-input',str(original/'artifacts/benchmark-8192-20261120/input/A_batch.bin'),'--artifacts',str(out/f'benchmark-b{b}'),
                '--reference-root',str(static/'artifacts/refined-size-benchmark-20261129'),'--sizes','512','1024','4096','--block',str(b),
                '--abba-groups','2','--device',str(a.device)]
            existing=out/f'benchmark-b{b}/results.json'
            reusable=False
            if a.resume and existing.exists():
                v=json.loads(existing.read_text())
                reusable=(v['executable_sha256']==dict(baseline=sha256(legacy),candidate=sha256(exe)) and
                    len(v['cases'])==3 and all(len(c['runs'])==16 and len(c['summary'])==2 for c in v['cases']))
            if not reusable:run(f'benchmark-b{b}',command)
            else:print(f'reused completed benchmark-b{b}',flush=True)
            d=json.loads((out/f'benchmark-b{b}/results.json').read_text())
            for c in d['cases']:
                for q in (False,True):
                    x=next(x for x in c['runs'] if x['binary']=='baseline' and x['compute_q']==q)
                    y=next(x for x in c['runs'] if x['binary']=='candidate' and x['compute_q']==q)
                    assert x['output_sha256']==y['output_sha256'] and x['sweeps']==y['sweeps'],(b,c['size'],q,'changed result')
            run(f'performance-gate-b{b}',['python3','tests/check_gram_performance.py','--results',str(out/f'benchmark-b{b}/results.json'),'--sizes','512','1024'])
    if a.stage in ('full','all'):
        for b in (16,32):
            for n in (512,1024,4096):
                c=out/f'benchmark-b{b}'/str(n)
                run(f'full-b{b}-{n}',['python3','tests/validate_output_exact.py','--input',str(c/'input/A_batch.bin'),
                    '--output',str(c/'candidate-q_on'),'--reference-sigma',str(c/'reference_sigma.npy'),'--result',str(c/'full_validation.json')])
    if a.stage in ('original','all'):
        for b in (16,32):
            run(f'original-b{b}',['python3','tests/benchmark_refined_sizes.py','--baseline',str(original/'build-rectangular-qr/jacobi_svd_main'),
                '--candidate',str(exe),'--source-input',str(original/'artifacts/benchmark-8192-20261120/input/A_batch.bin'),
                '--artifacts',str(out/f'original-b{b}'),'--reference-root',str(static/'artifacts/refined-size-benchmark-20261129'),
                '--sizes','512','1024','4096','--block',str(b),'--abba-groups','2','--device',str(a.device)])
            d=json.loads((out/f'original-b{b}/results.json').read_text())
            prior=json.loads((out/f'benchmark-b{b}/results.json').read_text())
            for c,previous in zip(d['cases'],prior['cases']):
                assert c['input_sha256']==previous['input_sha256']
                for q in (False,True):
                    x=next(x for x in c['runs'] if x['binary']=='candidate' and x['compute_q']==q)
                    y=next(x for x in previous['runs'] if x['binary']=='candidate' and x['compute_q']==q)
                    assert x['output_sha256']==y['output_sha256'] and x['sweeps']==y['sweeps']
    if a.stage in ('profile','all'):
        fields=['screen_calls','accurate_dots','refinement_ticks_including_dots','dot_ticks','solver_calls','solver_ticks_excluding_refinement']
        records=[]
        for b in (16,32):
            for n in (512,1024):
                case=out/f'benchmark-b{b}'/str(n)
                for q in (False,True):
                    mode='q_on' if q else 'q_off'
                    for name in ('legacy','fused'):
                        target=out/f'profile-b{b}-{n}-{mode}-{name}'
                        cmd=[str(r/f'build-profile-{name}/jacobi_svd_main'),str(a.device),str(n),str(n),'1','0','200','--block',str(b),
                            '--gram-partials','--qr','off','--tol','1.1920928955078125e-7','--input-dir',str(case/'input'),'--output-dir',str(target)]
                        if q:cmd+=['--compute-u']
                        run(target.name,cmd)
                        m=json.loads((target/'metrics.json').read_text());prof=m['gram_refinement_profile']
                        assert prof['fields']==fields and all(v<0xffffffff for row in prof['aiv'] for v in row)
                        reference=case/f"{'baseline' if name=='legacy' else 'candidate'}-{mode}"
                        for f in ['B_rot.bin','sigma.bin','Vt.bin']+(['Q.bin','Q_order.bin'] if q else []):
                            assert sha256(target/f)==sha256(reference/f),(b,n,q,name,'profile changed output')
                        if name=='fused':assert sum(row[4] for row in prof['aiv'])==m['sweeps']*(n//b)*(n//b-1)//2
                        profile_exe=r/f'build-profile-{name}/jacobi_svd_main'
                        records.append(dict(block=b,size=n,compute_q=q,variant=name,sweeps=m['sweeps'],aiv=prof['aiv'],fields=fields,
                            executable=str(profile_exe),executable_sha256=sha256(profile_exe),
                            totals={f:sum(row[i] for row in prof['aiv']) for i,f in enumerate(fields)},metrics=str(target/'metrics.json')))
                        (out/'profile-results.json').write_text(json.dumps(records,indent=2)+'\n')
    print('stage complete: '+a.stage,flush=True)


if __name__=='__main__':main()
