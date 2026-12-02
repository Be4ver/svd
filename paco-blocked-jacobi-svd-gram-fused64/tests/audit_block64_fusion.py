#!/usr/bin/env python3
"""Audit block64 selection, correctness, timings and protected baselines."""
import json
from pathlib import Path

from verify_shape_support import sha256


def main():
    root = Path(__file__).resolve().parents[1]
    out = root / 'artifacts/block64-fusion-20261129'
    load = lambda name: json.loads((out / name).read_text())
    baseline_refined = root.parent / 'paco-blocked-jacobi-svd-baseline-refined'
    original = root.parent / 'paco-blocked-jacobi-svd'
    block32 = root.parent / 'paco-blocked-jacobi-svd-gram-fused'
    assert sha256(baseline_refined / 'build-refined-allblocks/jacobi_svd_main') == \
        'c45d7510b986dced07bc5e675e3209c50cd77d5099529dc3967ac81b1443a56f'
    assert sha256(original / 'build-rectangular-qr/jacobi_svd_main') == \
        '7b7f80a49b1c6105bf552af589331b191f91a98e46cd4e6e076e3d3173f33781'
    assert sha256(block32 / 'build-fused/jacobi_svd_main') == \
        'b401d5de72fc9b2e86b964d26fff6e6e0f01fef368ffb9c4df6d6f6cbd925fd5'
    refined_manifest = json.loads((baseline_refined / 'docs/source-manifest.json').read_text())['candidate_sources']
    original_manifest = json.loads((baseline_refined / 'docs/original-source-sha256.json').read_text())
    assert all(sha256(baseline_refined / p) == v['sha256'] for p, v in refined_manifest.items())
    assert all(sha256(original / p) == h for p, h in original_manifest.items())
    env = load('environment.json')
    assert all(env['equal_options_except_fusion_macro'].values())
    blocksize_env = load('blocksize-environment.json')
    assert all(blocksize_env['equal_normalized_build_options'].values())
    exe = root / 'build-fused64/jacobi_svd_main'
    assert sha256(exe) == env['builds']['fused64']['executable_sha256']

    auto = load('auto-selection/auto-block-selection.json')
    assert auto['passed'] and [(c['rows'], c['actual_block']) for c in auto['cases']] == \
        [(1023, 16), (1024, 32), (4095, 32), (4096, 64), (8192, 64), (512, 64)]
    fixture_count = 0
    for name in ('active', 'inactive', 'tail-active', 'last-active', 'last-inactive'):
        f = load(f'fixture-{name}/result.json')['cases']['refined']
        assert f['reference_active'] == f['device_active'] and f['normalized_error'] < 1e-12
        fixture_count += 1
    short = load('short-exclusion/result.json')
    assert short['passed'] and short['outputs_bitwise_equal']
    fixture_count += 1

    abba = load('benchmark/results.json')
    assert abba['executable_sha256']['candidate'] == sha256(exe)
    abba_runs = 0
    for case in abba['cases']:
        assert len(case['runs']) == 16
        for q in (False, True):
            values = [r for r in case['runs'] if r['q_on'] == q]
            old = next(r for r in values if r['binary'] == 'baseline')
            new = next(r for r in values if r['binary'] == 'candidate')
            assert old['output_sha256'] == new['output_sha256']
            assert old['sweeps'] == new['sweeps'] and old['sweeps'] == (19 if case['size'] == 4096 else 20)
            for r in values:
                output_dir = Path(r['command'][r['command'].index('--output-dir') + 1])
                metrics = json.loads((output_dir / 'metrics.json').read_text())
                assert metrics['converged'] and metrics['sweeps'] == r['sweeps']
                assert all(sha256(output_dir / f) == h for f, h in r['output_sha256'].items())
            for name in ('baseline', 'candidate'):
                checked = [r['validation'] for r in values if r['binary'] == name and r['validation'] is not None]
                assert len(checked) == 1
                assert checked[0]['sigma'] < 5e-5 and max(checked[0].values()) < 2e-4
        abba_runs += len(case['runs'])

    tradeoff = load('blocksize-tradeoff/results.json')
    tradeoff_runs = 0
    for case in tradeoff['cases']:
        assert len(case['runs']) == 16
        for block in (32, 64):
            for q in (False, True):
                values = [r for r in case['runs'] if r['block'] == block and r['q_on'] == q]
                assert len(values) == 4 and len({tuple(sorted(r['output_sha256'].items())) for r in values}) == 1
                assert all(r['sweeps'] == values[0]['sweeps'] for r in values)
                first = next(r for r in values if r['numerical'] is not None)
                assert first['numerical']['sigma'] < 5e-5
        tradeoff_runs += len(case['runs'])

    profiles = load('profile/profile-results.json')
    assert len(profiles) == 4
    for n in (4096, 8192):
        old, new = [next(r for r in profiles if r['size'] == n and r['variant'] == v)
                    for v in ('legacy', 'fused')]
        pairs = old['sweeps'] * (n // 64) * (n // 64 - 1) // 2
        assert new['totals']['solver_calls'] == pairs < old['totals']['solver_calls']
        assert old['totals']['accurate_dots'] == new['totals']['accurate_dots']
        assert [r[:2] for r in old['aiv']] == [r[:2] for r in new['aiv']]
    result = dict(passed=True, protected_refined_source_files=len(refined_manifest),
        protected_original_source_files=len(original_manifest), auto_selection_cases=len(auto['cases']),
        fixtures=fixture_count, block64_abba_launches=abba_runs, blocksize_tradeoff_launches=tradeoff_runs,
        diagnostic_launches=len(profiles), outputs_and_sweeps_preserved_for_block64=True,
        strict_fp64_posterior_stop_claimed=False, production_executable_sha256=sha256(exe))
    (out / 'final-audit.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
