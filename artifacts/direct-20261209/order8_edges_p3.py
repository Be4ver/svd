"""Order8 narrow/tail32 accuracy, convergence and option regressions."""
import argparse
import atexit
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path.insert(0, '/home/zhushengrui/project/BatchedGesvdj')
from benchmark_comparison import validate

p = argparse.ArgumentParser()
p.add_argument('--exe', type=Path, required=True)
p.add_argument('--root', type=Path, required=True)
p.add_argument('--policy', type=int, default=3)
a = p.parse_args()
a.root.mkdir(parents=True, exist_ok=True)
exe_sha = hashlib.sha256(a.exe.read_bytes()).hexdigest()
meta = dict(exe_sha256=exe_sha, policy=a.policy)
meta_file = a.root / 'metadata.json'
if meta_file.exists():
    assert json.loads(meta_file.read_text()) == meta
meta_file.write_text(json.dumps(meta, indent=2))
server = subprocess.Popen([str(a.exe), '--experiment-server'], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, bufsize=1)


def close():
    if server.poll() is None:
        server.stdin.close()
        server.wait(timeout=30)


atexit.register(close)


def run(name, data, q, extra=()):
    case = a.root / name
    saved = case / 'result.json'
    if saved.exists():
        return json.loads(saved.read_text())
    inp, out = case / 'input', case / 'output'
    inp.mkdir(parents=True, exist_ok=True)
    out.mkdir(exist_ok=True)
    data.tofile(inp / 'A_batch.bin')
    batch, rows, cols = data.shape
    cmd = [str(rows), str(cols), str(batch), '--device', '0', '--block', '16',
           '--max-sweeps', '200', '--tol', '1.1920929e-7', '--repeat', '1',
           '--sort', '--order8-policy', str(a.policy), '--sweep-diagnostics',
           '--input-dir', str(inp), '--output-dir', str(out)]
    if q:
        cmd.append('--compute-q')
    cmd += list(extra)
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
    (case / 'run.log').write_text(''.join(log))
    m = json.loads((out / 'metrics.json').read_text())
    errors = validate(data, out, q, sorted_output='--no-sort' not in extra)
    assert m['converged'] and m['completed_matrices'] == batch, m
    assert sum(m['worker_completed_counts']) == batch
    counts = np.fromfile(out / 'matrix_sweeps.bin', np.int32)
    assert len(counts) == batch and int(counts.sum()) == m['total_sweeps']
    if '--fixed-sweeps' in extra:
        assert (counts == 20).all(), counts
    r = dict(case=name, shape=list(data.shape), compute_q=q, errors=errors,
             converged=m['converged'], average_sweeps=m['average_sweeps'],
             max_sweeps=m['sweeps'], total_sweeps=m['total_sweeps'],
             resident_tail_width=m['l2_plan']['resident_tail_width'],
             input_sha256=hashlib.sha256((inp / 'A_batch.bin').read_bytes()).hexdigest(),
             matrix_sweeps_sha256=hashlib.sha256(counts.tobytes()).hexdigest())
    expected_width = 32 if cols <= 8 and a.policy & 4 else 16
    assert r['resident_tail_width'] == expected_width, r
    saved.write_text(json.dumps(r, indent=2))
    print(json.dumps(r), flush=True)
    return r


results = []
for tail in range(1, 33):
    batch = 40 * tail
    data = np.random.default_rng(20261209 + tail).standard_normal((batch, 8, 8)).astype(np.float32)
    data[0] = 0
    data[1, -1] = data[1, 0]
    data[2] *= np.float32(1e-25)
    data[3] *= np.float32(1e25)
    for q in (False, True):
        results.append(run(f'tail{tail}-q{int(q)}', data, q))

# Mixed tail groups, padded columns and ragged rows exercise both layouts.
for rows, cols in ((1, 1), (3, 5), (5, 7), (7, 8), (8, 1), (8, 15), (8, 24), (8, 32)):
    for batch in (1, 41, 121, 1281):
        data = np.random.default_rng(1234 + rows + cols + batch).standard_normal(
            (batch, rows, cols)).astype(np.float32)
        if batch > 1:
            data[0] = 0
            data[1] *= np.float32(1e-25)
            data[2] *= np.float32(1e25)
            data[3, -1] = data[3, 0]
        for q in (False, True):
            results.append(run(f'r{rows}-c{cols}-b{batch}-q{int(q)}', data, q, ('--no-sort',)))

for batch in (1, 41, 1281):
    data = np.random.default_rng(43 + batch).standard_normal((batch, 8, 8)).astype(np.float32)
    for q in (False, True):
        results.append(run(f'fixed-b{batch}-q{int(q)}', data, q,
                           ('--fixed-sweeps', '--max-sweeps', '20', '--tol', '1e-6')))
assert hashlib.sha256(a.exe.read_bytes()).hexdigest() == exe_sha
(a.root / 'results.json').write_text(json.dumps(results, indent=2))
print(f'PASS {len(results)} Order8 edge configurations', flush=True)
