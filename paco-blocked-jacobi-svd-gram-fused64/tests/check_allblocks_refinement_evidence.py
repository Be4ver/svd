#!/usr/bin/env python3
"""Audit block16/32 refinement correctness, stability and native ABBA evidence."""
import argparse
import json
from pathlib import Path
from verify_shape_support import sha256


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--artifacts', type=Path, required=True)
    args = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    original = root.parent / 'paco-blocked-jacobi-svd'
    load = lambda rel: json.loads((args.artifacts / rel).read_text())
    original_exe = original / 'build-rectangular-qr/jacobi_svd_main'
    refined_exe = root / 'build-refined-allblocks/jacobi_svd_main'
    assert sha256(original_exe) == '7b7f80a49b1c6105bf552af589331b191f91a98e46cd4e6e076e3d3173f33781'
    original_sources = json.loads((root / 'docs/original-source-sha256.json').read_text())
    assert all(sha256(original / name) == value for name, value in original_sources.items())
    assert sha256(root / 'build-refined/jacobi_svd_main') == '0fa0c19b15228eeb061a55fee9d5a8801eb08d61c97fec388ecbf0b18786a2c2'
    assert sha256(root / 'build-control/jacobi_svd_main') == '0661ad503a732d6d281f3420a21bfef02ac56918ad415511bfca592c8f5fff0e'
    environment = load('environment.json')
    assert all(environment['equal_after_build_path_normalization'].values())
    assert environment['builds']['baseline']['executable_sha256'] == sha256(original_exe)
    assert environment['builds']['candidate']['executable_sha256'] == sha256(refined_exe)
    red = load('red-results.json')
    assert {r['block'] for r in red} == {16, 32}
    assert all(r['expected_failure'] and r['result']['cases']['refined']['device_active'] and
               not r['result']['cases']['refined']['reference_active'] for r in red)
    fixtures = 0
    for block in (16, 32, 64):
        labels = ['inactive', 'active', 'tail-active'] + (['short-active'] if block != 64 else [])
        for label in labels:
            record = load(f'fixture-b{block}-{label}/result.json')
            new, old = record['cases']['refined'], record['cases']['original']
            assert new['reference_active'] == new['device_active']
            assert new['normalized_error'] < 1e-12
            if label == 'inactive':
                assert old['device_active'] and not new['device_active']
            else:
                assert new['device_active']
            fixtures += 1
    regression_launches = 0
    for block in (16, 32):
        regression = load(f'regression-b{block}/results.json')
        assert len(regression['cases']) == 7
        for case in regression['cases']:
            assert case['block'] == block and len(case['runs']) == 4
            runs = case['runs']
            assert all(r['converged'] and r['gram_threshold_refinement'] == 'sparse_double_single' for r in runs)
            assert runs[0]['output_sha256'] == runs[1]['output_sha256']
            assert runs[2]['output_sha256'] == runs[3]['output_sha256']
            assert all(runs[0]['output_sha256'][f] == runs[2]['output_sha256'][f] for f in runs[0]['output_sha256'])
            regression_launches += len(runs)
    summary, full_checks, timing_launches = {}, {}, 0
    for block in (16, 32):
        timing = load(f'benchmark-b{block}/results.json')
        assert timing['block'] == block and timing['abba_groups_per_q_mode'] == 2
        assert timing['executable_sha256'] == dict(baseline=sha256(original_exe), candidate=sha256(refined_exe))
        assert timing['source_sha256'] == sha256(Path(timing['source_input']))
        assert [c['size'] for c in timing['cases']] == [512, 1024, 4096]
        summary[str(block)] = []
        for case in timing['cases']:
            size = case['size']
            assert len(case['runs']) == 16 and len(case['summary']) == 2
            for name in ('baseline', 'candidate'):
                outputs = []
                for q_on in (False, True):
                    runs = [r for r in case['runs'] if r['binary'] == name and r['compute_q'] == q_on]
                    assert len(runs) == 4 and all(r['converged'] for r in runs)
                    assert all(r['output_sha256'] == runs[0]['output_sha256'] for r in runs)
                    assert runs[0]['numerical'] is not None
                    assert max(runs[0]['numerical'].values()) < 2e-4
                    for r in runs:
                        cmd = r['command']
                        assert cmd[cmd.index('--block') + 1] == str(block)
                        assert cmd[cmd.index('--qr') + 1] == 'off' and '--gram-partials' in cmd
                        output = Path(cmd[cmd.index('--output-dir') + 1])
                        metrics = json.loads((output / 'metrics.json').read_text())
                        assert metrics['kernel_launches_per_run'] == 1
                        assert metrics['core_local_pipeline']
                        assert all(sha256(output / f) == value for f, value in r['output_sha256'].items())
                        if name == 'candidate':
                            assert r['gram_refinement'] == 'sparse_double_single'
                        assert sha256(Path(cmd[cmd.index('--input-dir') + 1]) / 'A_batch.bin') == case['input_sha256']
                    outputs.append(runs[0]['output_sha256'])
                assert all(outputs[0][f] == outputs[1][f] for f in outputs[0])
            full = load(f'benchmark-b{block}/{size}/full_validation.json')
            assert full['converged'] and full['all_finite']
            assert full['sigma_relative_max'] < 5e-5
            assert max(full[k] for k in ('b_row_orthogonality_max_relative', 'vt_orthogonality_max_abs',
                'q_orthogonality_max_abs', 'b_equals_q_a_relative', 'svd_reconstruction_relative')) < 1e-4
            full_checks[f'b{block}-{size}'] = full
            baseline_full = load(f'benchmark-b{block}/{size}/baseline_full_validation.json')
            assert baseline_full['converged'] and baseline_full['all_finite']
            assert baseline_full['sigma_relative_max'] < 5e-5
            assert max(baseline_full[k] for k in ('b_row_orthogonality_max_relative', 'vt_orthogonality_max_abs',
                'q_orthogonality_max_abs', 'b_equals_q_a_relative', 'svd_reconstruction_relative')) < 1e-4
            full_checks[f'original-b{block}-{size}'] = baseline_full
            summary[str(block)].append(dict(size=size, summary=case['summary']))
            timing_launches += len(case['runs'])
    result = dict(passed_for_original_fp32_contract=True, original_baseline_preserved=True,
        old_block64_only_build_preserved=True, new_executable_sha256=sha256(refined_exe),
        red_cases=2, green_fixtures=fixtures, regression_launches=regression_launches,
        abba_launches=timing_launches, full_matrix_checks=len(full_checks),
        strict_fp64_stopping_satisfied=all(v['fp64_pairs_above_original_threshold'] == 0
            for k, v in full_checks.items() if not k.startswith('original-')),
        timing=summary, full_validation=full_checks)
    (args.artifacts / 'final-audit.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k not in ('timing', 'full_validation')}, indent=2))


if __name__ == '__main__':
    main()
