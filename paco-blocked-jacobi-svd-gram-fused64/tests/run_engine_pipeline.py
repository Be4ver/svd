"""Check paired column tails, rotation-slot lifetime, and actual Q on hardware."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from run_compute_u import validate_q
from run_npu import log_path, validate_execution


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exe', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--artifacts', type=Path, required=True)
    args = parser.parse_args()
    rng = np.random.default_rng(20261121)
    results = []
    for block in (16, 32, 64):
        for cols in (1, 127, 129, 257):
            # nb=6, 9 jobs / 3 AICs: both lanes and multiple jobs per lane.
            # Three fixed sweeps reuse both R slots; repeat2 resets everything.
            rows, batch, aiv = 5 * block - 1, 3, 6
            a = rng.normal(size=(batch, rows, cols)).astype(np.float32)
            root = args.artifacts / f'b{block}-c{cols}'
            inp = root / 'input'
            inp.mkdir(parents=True, exist_ok=True)
            a.tofile(inp / 'A_batch.bin')
            command = ['0', str(rows), str(cols), str(batch), str(aiv), '3',
                       '--block', str(block), '--fixed-sweeps', '--repeat', '2',
                       '--input-dir', str(inp.resolve())]
            record = {'block': block, 'rows': rows, 'cols': cols, 'batch': batch}
            try:
                hashes, execution = {}, {}
                for name, exe, q in [('base_off', args.baseline, False),
                                     ('candidate_off', args.exe, False),
                                     ('base_on', args.baseline, True),
                                     ('candidate_on', args.exe, True)]:
                    out = root / name
                    cmd = [str(exe.resolve())] + command + ['--output-dir', str(out.resolve())]
                    if q:
                        cmd.append('--compute-u')
                    run = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
                    log_path(root, name + '.log').write_text(run.stdout + run.stderr)
                    assert run.returncode == 0, (name, run.stdout, run.stderr)
                    metrics = validate_execution(out)
                    assert metrics['sweeps'] == 3 and len(metrics['stream_ms']) == 2, metrics
                    execution[name] = {k: metrics[k] for k in ('sweeps', 'converged')}
                    files = ['B_rot.bin', 'sigma.bin', 'Vt.bin']
                    if q:
                        files += ['Q.bin', 'Q_order.bin']
                        record[name + '_q'] = validate_q(a, out, require_reconstruction=False)
                    hashes[name] = {f: hashlib.sha256((out / f).read_bytes()).hexdigest() for f in files}
                assert hashes['base_off'] == hashes['candidate_off'], hashes
                assert hashes['base_on'] == hashes['candidate_on'], hashes
                assert all(v == execution['base_off'] for v in execution.values()), execution
                assert all(hashes['candidate_on'][f] == digest
                           for f, digest in hashes['candidate_off'].items()), hashes
                record.update(pass_=True, output_sha256=hashes, execution=execution)
                record['pass'] = record.pop('pass_')
            except (AssertionError, OSError, ValueError, subprocess.TimeoutExpired) as error:
                record.update({'pass': False, 'error': str(error)})
            results.append(record)
            (args.artifacts / 'results.json').write_text(json.dumps(results, indent=2))
            print(json.dumps(record), flush=True)
            if not record['pass']:
                return 1
    print(f'{len(results)}/{len(results)} passed')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
