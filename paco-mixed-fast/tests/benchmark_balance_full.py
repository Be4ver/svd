#!/usr/bin/env python3
"""Resumable batch-one paired timings using a single ACL context and bounded input queue."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
import multiprocessing
import os
from pathlib import Path
import select
import subprocess
import tempfile
import time

import numpy as np

from benchmark_balance import cases_from_csv, make_input, measure, sha
from balance_guard import Occupancy, matched_group
from balance_table import export, orders, repeats, validate
from validate_mixed import preflight


class Resident:
    """The worker shares only its runtime. Each command creates a fresh solver."""
    def __init__(self, path):
        self.path = path.resolve()
        self.digest = sha(self.path)
        self.process = None

    def close(self):
        proc, self.process = self.process, None
        if proc is None:
            return
        try:
            proc.stdin.close()
            proc.wait(timeout=90)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            proc.stdout.close()
        if proc.returncode != 0:
            raise RuntimeError(f'worker exited with {proc.returncode}')

    def solve(self, args, log):
        if args[1] != '1' or Path(args[0]).resolve() != self.path:
            raise ValueError('expected the configured worker and logical device 1')
        if self.process is None:
            preflight(log)
            self.process = subprocess.Popen([str(self.path)], stdin=subprocess.PIPE,
                                            stdout=subprocess.PIPE, stderr=log, bufsize=0)
            self.guard = Occupancy(self.process.pid)
        elif time.monotonic() >= self.guard.next_sample:
            self.guard.sample()
            self.guard.verify()
        proc = self.process
        # The host reader uses std::quoted. Never pass command strings to a shell.
        if any('\n' in a or '\r' in a or '\x00' in a for a in args):
            raise ValueError('invalid worker argument')
        command = ' '.join(json.dumps(a, ensure_ascii=False) for a in args[1:])
        log.flush()
        start = log.tell()
        proc.stdin.write((command+'\n').encode())
        pending = b''
        deadline = time.monotonic() + 600
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                proc.kill()
                proc.wait()
                raise TimeoutError('no completion from Jacobi worker')
            interval = self.guard.next_sample - time.monotonic()
            if interval <= 0:
                self.guard.sample()
                continue
            if not select.select([proc.stdout], [], [], min(remaining, interval))[0]:
                continue
            data = os.read(proc.stdout.fileno(), 65536)
            if not data:
                raise RuntimeError('worker exited before completing the case')
            pending += data
            while b'\n' in pending:
                line, pending = pending.split(b'\n', 1)
                print(line.decode(errors='replace'), file=log)
                if line.startswith(b'DONE '):
                    log.flush()
                    self.guard.verify(int(line.split()[1]), log, start)
                    if line.strip() != b'DONE 0':
                        raise RuntimeError(f'failed solve {line!r}, see {log.name}')
                    return


def configure_cpu(counter, threads):
    with counter.get_lock():
        index = counter.value
        counter.value += 1
    available = sorted(os.sched_getaffinity(0))
    selected = available[index*threads:(index+1)*threads]
    if selected:
        os.sched_setaffinity(0, selected)
    os.nice(8)


def generate(case, row, directory, generator):
    folder = directory/row['case_id']
    folder.mkdir()
    data, m, n = make_input(case, folder, generator, None)
    if (data/'A_batch.bin').stat().st_size != m*n*4:
        raise ValueError('incomplete matrix')
    return case, row, data, sha(data/'A_batch.bin')


def residual(data, dest, m, n, index):
    def apply(name, shape, x):
        return np.memmap(name, mode='r', dtype=np.float32, shape=shape) @ x

    probes = np.random.default_rng(4126+index).standard_normal((n, 3))
    reference = apply(data/'A_batch.bin', (m, n), probes)
    sigma = np.fromfile(dest/'sigma.bin', np.float32)
    right = sigma[:, None] * apply(dest/'Vt.bin', (n, n), probes)
    approximation = apply(dest/'Q.bin', (m, n), right)
    return float(np.linalg.norm(reference-approximation)/np.linalg.norm(reference))


def evaluate(item, worker, log):
    case, row, data, digest = item
    idx, m, n = (int(row[k]) for k in ('case_id', 'm', 'n'))
    record = dict(case=case, source_row=row, input_sha256=digest)

    def inspect(folder, metrics):
        record.update(probe_residual=residual(data, folder, m, n, idx),
                      tolerance=metrics['tolerance'], seed_block=metrics['stage1_block'],
                      finish_block=metrics['stage3_block'])

    for mode, variants in orders(idx).items():
        trials = []
        for schedule in variants:
            check = inspect if mode == 'withU' and schedule == 'auto' else None
            t = measure(worker.path, schedule, m, n, data, case, mode, repeats(m, n), log,
                        worker=worker, inspect_output=check)
            t.pop('args')
            t['variant'] = 'candidate' if schedule == 'auto' else 'baseline'
            trials.append(t)
        record[mode] = trials
    worker.guard.sample()
    worker.guard.verify()
    validate(record, worker.digest)
    return record


def run(a, inputs):
    ctx = multiprocessing.get_context('spawn')
    worker = Resident(a.worker)
    output = a.out/'cases'
    output.mkdir(parents=True, exist_ok=True)
    manifest = a.out/'manifest.json'
    identity = dict(worker=worker.digest, generator=sha(a.generator), table=sha(a.csv),
                    guard=sha(Path(__file__).with_name('balance_guard.py')),
                    driver=sha(Path(__file__)), measurement=sha(Path(__file__).with_name('benchmark_balance.py')),
                    table_script=sha(Path(__file__).with_name('balance_table.py')), threads=a.threads)
    if manifest.exists() and json.loads(manifest.read_text()) != identity:
        raise ValueError('different configuration in checkpoint directory')
    if not manifest.exists():
        manifest.write_text(json.dumps(identity, indent=2)+'\n')
    pending = []
    for case, row in inputs:
        path = output/(row['case_id']+'.json')
        if path.exists():
            saved = json.loads(path.read_text())
            if saved['source_row'] != row:
                raise ValueError('checkpoint source differs')
            validate(saved, worker.digest)
        else:
            pending.append((case, row))
    pending.sort(key=lambda p: tuple(int(p[1][k]) for k in ('m', 'n', 'case_id')))
    queue = iter(pending)
    total = len(inputs)-len(pending)
    print('Resuming', total, 'of', len(inputs), flush=True)
    if not pending:
        return
    with tempfile.TemporaryDirectory(prefix='jacobi-pairs-') as tmp, \
            (a.out/'device.log').open('a') as log, \
            ProcessPoolExecutor(a.workers, mp_context=ctx, initializer=configure_cpu,
                                initargs=(ctx.Value('i', 0), a.threads)) as pool:
        active = set()

        def enqueue():
            job = next(queue, None)
            if job:
                active.add(pool.submit(generate, *job, Path(tmp), a.generator))

        try:
            for _ in range(a.workers+2):
                enqueue()
            while active:
                done, _ = wait(active, return_when=FIRST_COMPLETED, timeout=5)
                if not done:
                    worker.close()
                for future in sorted(done, key=lambda f: int(f.result()[1]['case_id'])):
                    active.remove(future)
                    item = future.result()
                    record = matched_group(lambda: evaluate(item, worker, log), log, worker.close)
                    (item[2]/'A_batch.bin').unlink()
                    item[2].rmdir()
                    dest = output/(item[1]['case_id']+'.json')
                    dest.with_suffix('.tmp').write_text(json.dumps(record, allow_nan=False))
                    dest.with_suffix('.tmp').replace(dest)
                    total += 1
                    if total % 24 == 0:
                        worker.close()  # recheck physical NPU 7 before opening another context
                    if total <= 4 or total % 16 == 0 or total == len(inputs):
                        print(time.strftime('%T'), total, '/', len(inputs), item[0],
                              'probe', format(record['probe_residual'], '.3g'), flush=True)
                    enqueue()
        finally:
            worker.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--csv', type=Path, required=True)
    p.add_argument('--generator', type=Path, required=True)
    p.add_argument('--worker', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--case-ids', nargs='+', type=int)
    p.add_argument('--previous', type=Path, help='optional prior runs as a compressed JSONL')
    a = p.parse_args()
    if min(a.workers, a.threads) < 1 or a.workers*a.threads > len(os.sched_getaffinity(0)):
        p.error('limit generation workers and threads to the available CPU cores')
    os.environ.update(OPENBLAS_NUM_THREADS=str(a.threads), OMP_NUM_THREADS=str(a.threads))
    inputs = cases_from_csv(a.csv, a.case_ids)
    run(a, inputs)
    export(a.out, inputs, a.previous)


if __name__ == '__main__':
    main()
