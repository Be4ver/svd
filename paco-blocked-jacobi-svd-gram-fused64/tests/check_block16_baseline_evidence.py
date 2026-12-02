#!/usr/bin/env python3
"""Audit same-input block16 timing, numerical identity and retained baseline."""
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
    report = json.loads((args.artifacts / 'results.json').read_text())
    assert report['block'] == 16 and report['device'] == 1
    assert report['abba_groups_per_q_mode'] == 2
    assert report['executable_sha256']['baseline'] == sha256(original / 'build-rectangular-qr/jacobi_svd_main') == '7b7f80a49b1c6105bf552af589331b191f91a98e46cd4e6e076e3d3173f33781'
    assert report['executable_sha256']['candidate'] == sha256(root / 'build-refined/jacobi_svd_main')
    original_sources = json.loads((root / 'docs/original-source-sha256.json').read_text())
    assert all(sha256(original / name) == value for name, value in original_sources.items())
    assert report['source_sha256'] == sha256(Path(report['source_input']))
    assert [c['size'] for c in report['cases']] == [512, 1024, 4096]
    result = dict(passed=True, block=16, baseline='original fastest native circle',
                  candidate='refined native circle; block64 refinement inactive at block16',
                  launches=0, cases=[])
    for case in report['cases']:
        assert len(case['runs']) == 16 and len(case['summary']) == 2
        off_hashes = None
        for q_on in (False, True):
            mode_hashes = []
            for name in ('baseline', 'candidate'):
                runs = [r for r in case['runs'] if r['binary'] == name and r['compute_q'] == q_on]
                assert len(runs) == 4 and all(r['converged'] for r in runs)
                assert len({r['sweeps'] for r in runs}) == 1
                assert all(r['output_sha256'] == runs[0]['output_sha256'] for r in runs)
                assert runs[0]['numerical'] is not None and max(runs[0]['numerical'].values()) < 2e-4
                for run in runs:
                    cmd = run['command']
                    assert cmd[cmd.index('--block') + 1] == '16'
                    assert cmd[cmd.index('--qr') + 1] == 'off'
                    assert '--gram-partials' in cmd
                    output = Path(cmd[cmd.index('--output-dir') + 1])
                    metrics = json.loads((output / 'metrics.json').read_text())
                    assert metrics['kernel_launches_per_run'] == 1
                    if name == 'candidate':
                        assert run['gram_refinement'] == 'disabled'
                    assert sha256(Path(cmd[cmd.index('--input-dir') + 1]) / 'A_batch.bin') == case['input_sha256']
                mode_hashes.append(runs[0]['output_sha256'])
            assert mode_hashes[0] == mode_hashes[1], 'refined build changed block16 numerics'
            sweeps = {r['sweeps'] for r in case['runs'] if r['compute_q'] == q_on}
            assert len(sweeps) == 1
            if not q_on:
                off_hashes = mode_hashes[0]
            else:
                assert all(off_hashes[f] == mode_hashes[0][f] for f in off_hashes)
        result['launches'] += len(case['runs'])
        result['cases'].append(dict(size=case['size'], outputs_bitwise_equal=True,
            repeats_identical=True, q_toggle_b_sigma_vt_identical=True, summary=case['summary']))
    (args.artifacts / 'audit.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(passed=True, launches=result['launches'], sizes=[c['size'] for c in result['cases']],
                         outputs_bitwise_equal=True, refinement_active_at_block16=False)))


if __name__ == '__main__':
    main()
