"""Paired device timing. Use identical inputs for the two executables."""
import argparse
from contextlib import ExitStack
import csv
import json
from pathlib import Path
import random
import statistics
import subprocess
import tempfile
import time

import numpy as np


def shapes():
    rng = random.Random(9103)
    for i, lo in enumerate((6, 12, 20, 28)):
        h, k = rng.randrange(lo, (i+1)*8+1), rng.randrange(2, lo)
        yield (h, k) if i % 2 == 0 else (k, h)
    yield 32, 32
    yield rng.randrange(500, 1024), rng.randrange(33, 64)
    yield rng.randrange(33, 64), rng.randrange(1025, 4096)
    yield rng.randrange(513, 700), rng.randrange(701, 1024)
    yield 1024, 1024
    # Cover both sides of the direct-QR region and a generic square.
    yield rng.randrange(65, 256), rng.randrange(12, 32)
    order = rng.randrange(65, 192)
    yield order, order
    yield rng.randrange(512, 2048), rng.randrange(192, 320)


def resident_samples(worker, args, out, repeat):
    # Protocol of the persistent CLI worker. Start a fresh solve (and
    # therefore a fresh input preparation) on every line, reusing only ACL.
    command = ' '.join(json.dumps(s) for s in args) + '\n'
    records, requests = [], []
    for _ in range(repeat):
        start = time.perf_counter()
        worker.stdin.write(command)
        worker.stdin.flush()
        while True:
            line = worker.stdout.readline()
            if not line:
                raise RuntimeError('worker terminated')
            if line.startswith('DONE '):
                if line.strip() != 'DONE 0':
                    raise RuntimeError(line)
                break
        requests.append(1000 * (time.perf_counter()-start))
        records.append(json.loads((out / 'metrics.json').read_text()))
    return records, requests


def measure(exe, device, a, wd, repeat, worker):
    m, n = a.shape
    k = min(m, n)
    out = wd / 'out'
    args = [str(device), str(m), str(n), str(wd), str(out), '--compute-u', 'on', '--compute-vt', 'on']
    if worker is None:
        subprocess.run([str(exe.resolve()), *args, '--repeat', str(repeat)],
                       check=True, stdout=subprocess.DEVNULL)
        d = json.loads((out / 'metrics.json').read_text())
        assert d['converged'] and len(d['stream_ms']) == repeat
        streams = d['stream_ms']
        prepare, policy = [d.get('prepare_ms', 0.)], [d.get('fp16_policy_ms', 0.)]
        requests = []
    else:
        records, requests = resident_samples(worker, args, out, repeat)
        assert all(r['converged'] and len(r['stream_ms']) == 1 for r in records)
        d = records[-1]
        streams = [r['stream_ms'][0] for r in records]
        prepare = [r.get('prepare_ms', 0.) for r in records]
        policy = [r.get('fp16_policy_ms', 0.) for r in records]

    def read(name):
        return np.fromfile(out / (name + '.bin'), 'f').astype('d')
    u, s, vt = read('Q').reshape(m, k), read('sigma'), read('Vt').reshape(k, n)
    norm = np.linalg.norm
    res = norm((u*s) @ vt - a) / norm(a.astype('d'))
    orth = max(norm(u.T @ u - np.eye(k)), norm(vt @ vt.T - np.eye(k))) / np.sqrt(k)
    assert max(res, orth) < 1e-5 and np.all(np.diff(s) <= 0), (m, n, res, orth)
    return dict(m=m, n=n, algorithm=d['algorithm'], fp16=d.get('fp16_sweeps', 0),
                hot_ms=statistics.median(streams[1:]),
                prepare_ms=statistics.median(prepare[1:] or prepare),
                host_policy_ms=statistics.median(policy[1:] or policy),
                device_ms=statistics.median([x if d.get('stream_includes_prepare') else x+y
                                             for x, y in zip(streams[1:], prepare[1:])])
                if requests else '',
                request_ms=statistics.median(requests[1:]) if requests else '',
                residual=res, orth=orth, samples_ms=' '.join(map(str, streams)),
                prepare_samples_ms=' '.join(map(str, prepare)),
                requests_ms=' '.join(map(str, requests)))


def paired(workers, device, wd, repeat, log):
    """Alternate individual requests to reduce time-of-run and filesystem bias."""
    rng = np.random.default_rng(9103)
    writer = csv.writer(log, lineterminator='\n')
    writer.writerow(['m', 'n', 'rep', 'version', 'stream_ms', 'prepare_ms', 'request_ms', 'device_ms'])
    for m, n in shapes():
        a = rng.standard_normal((m, n), dtype='f')
        a.tofile(wd / 'A_batch.bin')
        for i in range(repeat):
            for tag in (('old', 'new') if i % 2 == 0 else ('new', 'old')):
                out = wd / tag
                args = [str(device), str(m), str(n), str(wd), str(out),
                        '--compute-u', 'on', '--compute-vt', 'on']
                records, times = resident_samples(workers[tag], args, out, 1)
                d = records[0]
                assert d['converged'] and len(d['stream_ms']) == 1
                if i:
                    writer.writerow([m, n, i, tag, d['stream_ms'][0], d.get('prepare_ms', 0.),
                                     round(times[0], 7), d['stream_ms'][0] +
                                     (0 if d.get('stream_includes_prepare') else d.get('prepare_ms', 0.))])
        log.flush()
        print(m, n, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('binary', type=Path)
    p.add_argument('--device', type=int, default=1)
    p.add_argument('--repeat', type=int, default=11)
    p.add_argument('--csv', type=Path, required=True)
    p.add_argument('--resident', action='store_true', help='Binary accepts quoted worker requests.')
    p.add_argument('--pair', type=Path, help='Alternate requests with this baseline worker.')
    args = p.parse_args()
    if not __debug__ or args.repeat < 2:
        p.error('run with assertions enabled and at least two samples')
    rng = np.random.default_rng(9103)
    with ExitStack() as stack, tempfile.TemporaryDirectory() as tmp, args.csv.open('w', newline='') as log:
        def launch(exe):
            return stack.enter_context(subprocess.Popen([str(exe.resolve())], stdin=subprocess.PIPE,
                                                       stdout=subprocess.PIPE, text=True))
        wd = Path(tmp)
        if args.pair:
            paired({'old': launch(args.pair), 'new': launch(args.binary)}, args.device, wd, args.repeat, log)
            return
        worker = launch(args.binary) if args.resident else None
        for i, shape in enumerate(shapes()):
            a = rng.standard_normal(shape, dtype='f')
            a.tofile(wd / 'A_batch.bin')
            row = measure(args.binary, args.device, a, wd, args.repeat, worker)
            if not i:
                writer = csv.DictWriter(log, list(row), lineterminator='\n')
                writer.writeheader()
            writer.writerow(row)
            log.flush()
            print(shape, row['hot_ms'], flush=True)


if __name__ == '__main__':
    main()
