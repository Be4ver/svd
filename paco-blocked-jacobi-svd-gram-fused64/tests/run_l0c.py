"""Verify the default L0C Gram path independently of a different reduction order."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from run_npu import log_path, validate, validate_execution
from run_compute_u import validate_q


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--exe', type=Path, required=True)
    p.add_argument('--artifacts', type=Path, required=True)
    args = p.parse_args()
    results = []
    rng = np.random.default_rng(20261122)
    for block in (16, 32, 64):
        for cols, cores, flags in ((31, 0, []), (129, 2, []), (257, 0, []),
                                   (4096, 2, []), (97, 4, ['--no-overlap']),
                                   (97, 4, ['--pipeline-jobs', '1'])):
            a = rng.normal(size=(3, 2*block+1, cols)).astype(np.float32)
            root = args.artifacts / f'b{block}_k{cols}_{flags[0] if flags else "local"}'
            inp = root/'input'; inp.mkdir(parents=True, exist_ok=True)
            a.tofile(inp/'A_batch.bin')
            modes = {}
            for q in (False, True):
                out = root/('on' if q else 'off')
                cmd = [str(args.exe.resolve()), '0', str(a.shape[1]), str(cols), '3', str(cores),
                       '200', '--block', str(block), '--repeat', '3',
                       '--input-dir', str(inp.resolve()), '--output-dir', str(out.resolve())] + flags
                if q: cmd.append('--compute-u')
                run = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
                log_path(root, out.name+'.log').write_text(run.stdout+run.stderr)
                assert run.returncode == 0, run.stdout+run.stderr
                metrics = validate_execution(out)
                assert metrics['converged'], metrics
                assert metrics['gram_accumulation'] == 'l0c_full_k'
                assert metrics['gram_fixpipe_calls_per_job'] == 1
                assert metrics['gram_atomic_add'] is False
                assert all(f'run={i} sweeps={metrics["sweeps"]} converged=1' in run.stdout for i in range(3))
                result = {'block': block, 'cols': cols, 'cores': cores, 'flags': flags,
                          'q': q, **validate(a, out), **metrics, 'pass': True}
                if q: result.update(validate_q(a, out))
                modes[q] = out
                results.append(result)
                (args.artifacts/'results.json').write_text(json.dumps(results, indent=2))
            for name in ('B_rot.bin', 'sigma.bin', 'Vt.bin'):
                assert (modes[False]/name).read_bytes() == (modes[True]/name).read_bytes()
            print('PASS', block, cols, flags, flush=True)
    print(len(results), 'passed', flush=True)


if __name__ == '__main__':
    main()
