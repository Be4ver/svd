"""Check the default resident Gram and the explicit partial-sum fallback."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from run_npu import validate, validate_execution
from run_compute_u import validate_q


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exe', type=Path, required=True)
    parser.add_argument('--artifacts', type=Path, required=True)
    args = parser.parse_args()
    args.artifacts.mkdir(parents=True, exist_ok=True)
    inp = args.artifacts/'input'
    inp.mkdir(exist_ok=True)
    a = np.random.default_rng(20261122).normal(size=(3, 65, 257)).astype(np.float32)
    a.tofile(inp/'A_batch.bin')
    results = []
    modes = (
        ('default', [], True),
        ('explicit', ['--gram-l0c'], True),
        ('partial', ['--gram-partials'], False),
        ('restore', ['--gram-partials', '--gram-l0c'], True),
        ('fallback', ['--gram-l0c', '--gram-partials'], False),
    )
    for name, flags, resident in modes:
        out = args.artifacts/name
        cmd = [str(args.exe.resolve()), '0', '65', '257', '3', '0', '200',
               '--block', '32', '--repeat', '3', '--compute-u',
               '--input-dir', str(inp.resolve()), '--output-dir', str(out.resolve())]+flags
        run = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        (args.artifacts/(name+'.log')).write_text(run.stdout+run.stderr)
        assert run.returncode == 0, run.stdout+run.stderr
        metrics = validate_execution(out)
        expected = 'l0c_full_k' if resident else 'gm_k128_partials'
        assert metrics['gram_accumulation'] == expected, (name, metrics['gram_accumulation'], expected)
        assert metrics['gram_fixpipe_calls_per_job'] == (1 if resident else 3)
        assert metrics['gram_atomic_add'] is (not resident)
        assert metrics['converged']
        assert all(f'run={i} sweeps={metrics["sweeps"]} converged=1' in run.stdout for i in range(3))
        results.append({'name': name, 'flags': flags, **metrics,
                        **validate(a, out), **validate_q(a, out), 'pass': True})
        (args.artifacts/'results.json').write_text(json.dumps(results, indent=2))
        print('PASS', name, flush=True)
    for group in (('default', 'explicit', 'restore'), ('partial', 'fallback')):
        for filename in ('B_rot.bin', 'sigma.bin', 'Vt.bin', 'Q.bin', 'Q_order.bin'):
            reference = (args.artifacts/group[0]/filename).read_bytes()
            assert all((args.artifacts/name/filename).read_bytes() == reference for name in group[1:])
    print('5 passed; default/explicit and partial/fallback outputs match', flush=True)


if __name__ == '__main__':
    main()
