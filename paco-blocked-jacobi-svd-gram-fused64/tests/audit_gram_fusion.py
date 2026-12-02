#!/usr/bin/env python3
"""Audit native fusion correctness, identical outputs, measured speed and preservation."""
import argparse
import json
from pathlib import Path
from verify_shape_support import sha256

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--artifacts',type=Path,required=True)
a=p.parse_args()
r=Path(__file__).resolve().parents[1]
old=r.parent/'paco-blocked-jacobi-svd-baseline-refined'
original=r.parent/'paco-blocked-jacobi-svd'
load=lambda f:json.loads((a.artifacts/f).read_text())
assert sha256(old/'build-refined-allblocks/jacobi_svd_main')=='c45d7510b986dced07bc5e675e3209c50cd77d5099529dc3967ac81b1443a56f'
assert sha256(original/'build-rectangular-qr/jacobi_svd_main')=='7b7f80a49b1c6105bf552af589331b191f91a98e46cd4e6e076e3d3173f33781'
protected=json.loads((old/'docs/source-manifest.json').read_text())['candidate_sources']
assert all(sha256(old/f)==v['sha256'] for f,v in protected.items())
original_sources=json.loads((old/'docs/original-source-sha256.json').read_text())
assert all(sha256(original/f)==v for f,v in original_sources.items())
env=load('environment.json');assert all(env['equal_options_except_explicit_feature_macros'].values())
assert env['builds']['fused']['sha256']==sha256(r/'build-fused/jacobi_svd_main')
assert load('red-performance-legacy.json')['expected_failure']
fixtures=regressions=timings=0
full={};tables={}
for b in [16,32,64]:
    labels=['inactive','active','tail-active']+(['short-active','last-inactive','last-active'] if b!=64 else [])
    for label in labels:
        f=load(f'fixture-b{b}-{label}/result.json')['cases']['refined']
        assert f['reference_active']==f['device_active'] and f['normalized_error']<1e-12
        fixtures+=1
for b in [16,32]:
    new=load(f'regression-b{b}/results.json')
    previous=json.loads((old/f'artifacts/allblocks-refinement-20261129/regression-b{b}/results.json').read_text())
    assert len(new['cases'])==7
    for c,d in zip(new['cases'],previous['cases']):
        assert c['input_sha256']==d['input_sha256'] and len(c['runs'])==4
        for x,y in zip(c['runs'],d['runs']):
            assert x['converged'] and x['output_sha256']==y['output_sha256'] and x['sweeps']==y['sweeps']
            regressions+=1
    d=load(f'benchmark-b{b}/results.json');assert d['block']==b and d['abba_groups_per_q_mode']==2
    assert d['executable_sha256']==dict(baseline=env['builds']['legacy']['sha256'],candidate=env['builds']['fused']['sha256'])
    tables[str(b)]=[]
    for c in d['cases']:
        assert len(c['runs'])==16 and len(c['summary'])==2
        for q in [False,True]:
            runs=[x for x in c['runs'] if x['compute_q']==q]
            assert all(x['output_sha256']==runs[0]['output_sha256'] and x['sweeps']==runs[0]['sweeps'] and x['converged'] for x in runs)
            mode='q_on' if q else 'q_off'
            if c['size'] in [512,1024]:
                assert c['summary'][mode]['candidate']['max_ms']<c['summary'][mode]['baseline']['min_ms']
        for x in c['runs']:
            cmd=x['command'];o=Path(cmd[cmd.index('--output-dir')+1])
            assert sha256(Path(cmd[cmd.index('--input-dir')+1])/'A_batch.bin')==c['input_sha256']
            assert all(sha256(o/f)==h for f,h in x['output_sha256'].items())
            m=json.loads((o/'metrics.json').read_text());assert m['core_local_pipeline'] and m['kernel_launches_per_run']==1
            assert 'gram_refinement_profile' not in m
            if x['binary']=='candidate':assert m['gram_refinement_placement']=='before_single_r_solve'
        v=load(f"benchmark-b{b}/{c['size']}/full_validation.json")
        assert v['converged'] and v['all_finite'] and v['sigma_relative_max']<5e-5
        assert max(v[k] for k in ['b_row_orthogonality_max_relative','vt_orthogonality_max_abs','q_orthogonality_max_abs','b_equals_q_a_relative','svd_reconstruction_relative'])<1e-4
        full[f"b{b}-{c['size']}"]=v
        tables[str(b)].append(dict(size=c['size'],summary=c['summary']))
        timings+=len(c['runs'])
original_tables={}
for b in [16,32]:
    d=load(f'original-b{b}/results.json')
    assert d['block']==b and d['abba_groups_per_q_mode']==2
    original_tables[str(b)]=[]
    for c in d['cases']:
        assert len(c['runs'])==16
        previous=next(x for x in load(f'benchmark-b{b}/results.json')['cases'] if x['size']==c['size'])
        assert c['input_sha256']==previous['input_sha256']
        for q in [False,True]:
            runs=[x for x in c['runs'] if x['compute_q']==q and x['binary']=='candidate']
            before=next(x for x in previous['runs'] if x['compute_q']==q and x['binary']=='candidate')
            assert len(runs)==4 and all(x['output_sha256']==before['output_sha256'] and x['sweeps']==before['sweeps'] for x in runs)
            assert all(x['converged'] for x in c['runs'])
            historical=json.loads((old/f'artifacts/allblocks-refinement-20261129/benchmark-b{b}/results.json').read_text())
            historical_case=next(v for v in historical['cases'] if v['size']==c['size'])
            historical_run=next(v for v in historical_case['runs'] if v['binary']=='baseline' and v['compute_q']==q)
            assert historical_case['input_sha256']==c['input_sha256']
            assert all(v['output_sha256']==historical_run['output_sha256'] and v['sweeps']==historical_run['sweeps']
                for v in c['runs'] if v['binary']=='baseline' and v['compute_q']==q)
        original_tables[str(b)].append(dict(size=c['size'],summary=c['summary']))
profiles=load('profile-results.json');assert len(profiles)==16
assert all(sha256(Path(v['executable']))==v['executable_sha256'] for v in profiles)
for b in [16,32]:
    for n in [512,1024]:
        for q in [False,True]:
            x=next(x for x in profiles if x['block']==b and x['size']==n and x['compute_q']==q and x['variant']=='legacy')
            y=next(x for x in profiles if x['block']==b and x['size']==n and x['compute_q']==q and x['variant']=='fused')
            assert y['totals']['solver_calls']==y['sweeps']*(n//b)*(n//b-1)//2
            assert x['totals']['solver_calls']>y['totals']['solver_calls']
            assert x['totals']['accurate_dots']==y['totals']['accurate_dots']>0
            assert [row[:2] for row in x['aiv']]==[row[:2] for row in y['aiv']]
result=dict(passed=True,protected_refined_source_files=len(protected),protected_original_source_files=len(original_sources),
    fixtures=fixtures,regression_launches=regressions,abba_launches=timings,original_abba_launches=96,full_matrix_checks=len(full),diagnostic_launches=len(profiles),
    outputs_and_sweeps_bitwise_preserved=True,strict_fp64_stopping_satisfied=all(v['fp64_pairs_above_original_threshold']==0 for v in full.values()),
    executable_sha256=env['builds']['fused']['sha256'],timing=tables,original_timing=original_tables,full_validation=full,profiles=profiles)
(a.artifacts/'final-audit.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k not in ['timing','original_timing','full_validation','profiles']},indent=2))
