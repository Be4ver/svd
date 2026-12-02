#!/usr/bin/env python3
"""Run native all-block refinement fixtures, regressions and same-input ABBA."""
import argparse
import json
from pathlib import Path
import subprocess


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', type=int, default=1)
    args = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    static = root.parent / 'paco-blocked-jacobi-svd-static'
    original = root.parent / 'paco-blocked-jacobi-svd'
    artifacts = root / 'artifacts/allblocks-refinement-20261129'
    artifacts.mkdir(parents=True, exist_ok=True)
    commands = []

    def run(label, command):
        commands.append(dict(label=label, command=command))
        (artifacts / 'commands.json').write_text(json.dumps(commands, indent=2) + '\n')
        print('starting ' + label, flush=True)
        with (root / 'logs' / ('allblocks-' + label + '.log')).open('w') as log:
            subprocess.run(command, cwd=root, stdout=log, stderr=subprocess.STDOUT, check=True)
        print('passed ' + label, flush=True)

    fixture = artifacts / 'fixture-bin'
    fixture.mkdir(parents=True, exist_ok=True)
    run('prepare-fixture', ['python3', 'tests/prepare_native_baseline_fixture.py', '--source',
                           str(root), '--output', str(fixture / 'main.cpp')])
    cann = '/usr/local/Ascend/ascend-toolkit/latest'
    for name, build in [('original', 'build-control'), ('refined', 'build-refined-allblocks')]:
        command = ['g++', '-O3', '-DNDEBUG', '-std=c++17', str(fixture / 'main.cpp'),
                   '-I' + str(root), '-I' + cann + '/include',
                   '-I' + str(root / build / 'include/blocked_fused')]
        if name == 'original':
            command.append('-DSVD_ENABLE_GRAM_REFINEMENT=0')
        command += [str(root / build / 'lib/libblocked_fused.a'), '-L' + cann + '/lib64']
        command += ['-l' + lib for lib in ('ascendcl', 'runtime', 'register', 'error_manager',
                    'profapi', 'ge_common_base', 'ascendalog', 'mmpa', 'dl', 'ascend_dump', 'c_sec')]
        command += ['-o', str(fixture / name)]
        run('build-fixture-' + name, command)
    panel = static / 'artifacts/order-root-cause/baseline-last-active-analysis.panel.npy'
    for block in (16, 32, 64):
        cases = [('inactive', []), ('active', ['--correlation', '1.3'])]
        if block != 64:
            cases += [('short-active', ['--columns', '512', '--correlation', '1.3']),
                      ('tail-active', ['--columns', '513', '--correlation', '1.3'])]
        else:
            cases += [('tail-active', ['--columns', '7169', '--correlation', '1.3'])]
        for label, extra in cases:
            name = f'fixture-b{block}-{label}'
            run(name, ['python3', 'tests/check_native_baseline_fixture.py', '--original',
                str(fixture / 'original'), '--refined', str(fixture / 'refined'), '--panel',
                str(panel), '--artifacts', str(artifacts / name), '--device', str(args.device),
                '--block', str(block), *extra])
    executable = root / 'build-refined-allblocks/jacobi_svd_main'
    for block in (16, 32):
        run(f'regression-b{block}', ['python3', 'tests/run_refinement_regression.py', '--exe',
            str(executable), '--artifacts', str(artifacts / f'regression-b{block}'),
            '--block', str(block), '--device', str(args.device)])
    source = original / 'artifacts/benchmark-8192-20261120/input/A_batch.bin'
    for block in (16, 32):
        run(f'benchmark-b{block}', ['python3', 'tests/benchmark_refined_sizes.py', '--baseline',
            str(original / 'build-rectangular-qr/jacobi_svd_main'), '--candidate', str(executable),
            '--source-input', str(source), '--artifacts', str(artifacts / f'benchmark-b{block}'),
            '--reference-root', str(static / 'artifacts/refined-size-benchmark-20261129'),
            '--sizes', '512', '1024', '4096', '--block', str(block), '--abba-groups', '2',
            '--device', str(args.device)])
    for block in (16, 32):
        for size in (512, 1024, 4096):
            case = artifacts / f'benchmark-b{block}' / str(size)
            for binary, filename in [('candidate', 'full_validation.json'),
                                     ('baseline', 'baseline_full_validation.json')]:
                run(f'full-{binary}-b{block}-{size}', ['python3', 'tests/validate_output_exact.py', '--input',
                    str(case / 'input/A_batch.bin'), '--output', str(case / f'{binary}-q_on'),
                    '--reference-sigma', str(case / 'reference_sigma.npy'),
                    '--result', str(case / filename)])


if __name__ == '__main__':
    main()
