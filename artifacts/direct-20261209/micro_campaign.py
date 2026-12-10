#!/usr/bin/env python3
"""Independent instruction ablations, with persistent ACL and serial launches."""
import argparse
import atexit
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

import numpy as np

sys.path.insert(0, '/home/zhushengrui/project/BatchedGesvdj')
sys.path.insert(0, '/tmp/BatchedGesvdj_order32_20261209')
from gen_matrix_batch import generate_batch
from benchmark_comparison import validate

p = argparse.ArgumentParser()
p.add_argument('--exe', type=Path, required=True)
p.add_argument('--root', type=Path, required=True)
p.add_argument('--orders', nargs='+', type=int, default=[8, 16, 24, 32])
p.add_argument('--batches', nargs='+', type=int, default=[1, 64, 256, 4096])
p.add_argument('--exponents', nargs='+', type=int, default=[2, 8])
p.add_argument('--policies', nargs='+', type=int, default=[0, 2, 4, 8, 16, 32, 64])
p.add_argument('--flag', default='--micro-policy')
p.add_argument('--timing', action='store_true')
p.add_argument('--rounds', type=int, default=3)
p.add_argument('--correctness-root', type=Path)
p.add_argument('--allow-different', action='store_true',
               help='timing mode: allow numerically equivalent output/sweep differences')
a = p.parse_args()
a.root.mkdir(parents=True, exist_ok=True)
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
exe_sha = sha(a.exe)
meta = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
meta['exe_sha256'] = exe_sha
meta_path = a.root / 'metadata.json'
if meta_path.exists():
    assert json.loads(meta_path.read_text()) == meta
else:
    meta_path.write_text(json.dumps(meta, indent=2) + '\n')
server = subprocess.Popen([str(a.exe), '--experiment-server'], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, bufsize=1)


def close_server():
    if server.poll() is None:
        server.stdin.close()
        server.wait(timeout=30)


atexit.register(close_server)


def launch(order, batch, inp, out, mode, policy):
    out.mkdir(parents=True, exist_ok=True)
    cmd = [str(order), str(order), str(batch), '--device', '0', '--block', '16',
           '--max-sweeps', '200', '--tol', '1.1920929e-7', '--repeat',
           '13' if a.timing else '1', '--sort', a.flag, str(policy),
           '--input-dir', str(inp), '--output-dir', str(out)]
    if not a.timing:
        cmd.append('--sweep-diagnostics')
    if mode == 'withU':
        cmd.append('--compute-q')
    server.stdin.write(' '.join(cmd) + '\n')
    server.stdin.flush()
    log = []
    while True:
        line = server.stdout.readline()
        if not line:
            raise RuntimeError((cmd, server.poll(), ''.join(log)[-6000:]))
        if line.strip() == 'EXPERIMENT_OK':
            break
        log.append(line)
    (out / 'run.log').write_text(''.join(log))
    return json.loads((out / 'metrics.json').read_text())


for order in a.orders:
    for batch in a.batches:
        for exponent in a.exponents:
            key = f'o{order}-b{batch}-k{exponent}'
            case = a.root / key
            inp = case / 'input'
            inp.mkdir(parents=True, exist_ok=True)
            # Independent reproducible input, shared across every policy/round.
            seed = 20261209 + 100003 * order + 37 * batch + exponent
            data, *_ = generate_batch(order, order, batch, 10.**exponent,
                                      seed=seed, dtype=np.float32, verbose=False)
            input_path = inp / 'A_batch.bin'
            if not input_path.exists():
                data.tofile(input_path)
            assert sha(input_path) == hashlib.sha256(data.tobytes()).hexdigest()
            input_sha = sha(input_path)
            for mode in ('withU', 'noU'):
                result_path = case / (mode + '.json')
                if result_path.exists():
                    continue
                reference = None
                if a.timing:
                    assert a.correctness_root
                    reference = json.loads((a.correctness_root / key / (mode + '.json')).read_text())
                    assert reference['input_sha256'] == input_sha
                    assert reference['exe_sha256'] == exe_sha
                results = {}
                for cycle in range(a.rounds if a.timing else 1):
                    sequence = a.policies if cycle % 2 == 0 else list(reversed(a.policies))
                    for policy in sequence:
                        out = case / f'{mode}-p{policy}'
                        metrics = launch(order, batch, inp, out, mode, policy)
                        names = ['B_rot.bin', 'sigma.bin', 'Vt.bin']
                        if mode == 'withU':
                            names += ['Q.bin', 'Q_order.bin']
                        outputs = {n: sha(out / n) for n in names}
                        r = {k: metrics[k] for k in ('converged', 'completed_matrices',
                             'average_sweeps', 'total_sweeps', 'phase_cycles')}
                        r['max_sweeps'] = metrics['sweeps']
                        r['outputs'] = outputs
                        if a.timing:
                            ref = reference['results'][str(policy)]
                            assert ref['accuracy_pass'] and ref['converged'], (key, mode, policy)
                            if not a.allow_different:
                                assert outputs == ref['outputs'], (key, mode, policy, 'output changed')
                                assert r['total_sweeps'] == ref['total_sweeps']
                            samples = metrics['stream_ms'][3:]
                            assert len(samples) == 10 and all(v > 0 for v in samples)
                            r.update(cycle=cycle, sequence=sequence, samples_ms=samples,
                                     min_ms=min(samples), median_ms=statistics.median(samples))
                            results.setdefault(str(policy), []).append(r)
                        else:
                            counts_path = out / 'matrix_sweeps.bin'
                            counts = np.fromfile(counts_path, np.int32)
                            assert len(counts) == batch
                            # Some isolated task3 trees retain the production status buffer
                            # contract but do not populate per-matrix diagnostics. In that
                            # case the aggregate metrics remain authoritative; when populated,
                            # enforce the stronger per-matrix sum check.
                            if np.all(counts >= 0):
                                assert int(counts.sum()) == metrics['total_sweeps']
                            r['matrix_sweeps_sha256'] = sha(counts_path)
                            r['matrix_sweeps_available'] = bool(np.all(counts >= 0))
                            base = results.get('0')
                            if base and outputs == base['outputs']:
                                r.update(errors=base['errors'], accuracy_pass=base['accuracy_pass'])
                            else:
                                try:
                                    r.update(errors=validate(data, out, mode == 'withU'), accuracy_pass=True)
                                except AssertionError as error:
                                    r.update(accuracy_pass=False, accuracy_failure=str(error))
                            if base:
                                r['output_identical_to_base'] = outputs == base['outputs']
                                r['matrix_sweeps_identical_to_base'] = r['matrix_sweeps_sha256'] == base['matrix_sweeps_sha256']
                            results[str(policy)] = r
                result = dict(order=order, batch=batch, exponent=exponent, mode=mode,
                              input_sha256=input_sha, exe_sha256=exe_sha, results=results)
                temp = result_path.with_suffix('.tmp')
                temp.write_text(json.dumps(result, indent=2) + '\n')
                os.replace(temp, result_path)
                if a.timing:
                    short = {k: statistics.median(vv['min_ms'] for vv in v) for k, v in results.items()}
                else:
                    short = {k: {kk: v.get(kk) for kk in ('converged', 'accuracy_pass',
                             'average_sweeps', 'max_sweeps', 'output_identical_to_base',
                             'matrix_sweeps_identical_to_base')} for k, v in results.items()}
                print(json.dumps(dict(case=key, mode=mode, results=short)), flush=True)
assert sha(a.exe) == exe_sha
print('CAMPAIGN COMPLETE', flush=True)
