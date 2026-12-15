"""Check for concurrent users while a paired timing is running on physical NPU 7."""
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.check_npu7_idle import parse_npu_smi


class RetryGroup(RuntimeError):
    """Discard every trial for this sample and repeat the idle check."""


def exclusive(status, pid):
    if status.idle:
        return True
    if status.aicore_percent is None or not status.processes:
        return False
    for line in status.processes:
        fields = line.replace('|', ' ').split()
        if len(fields) < 3 or fields[0] != '7' or fields[2] != str(pid):
            return False
    return True


class Occupancy:
    """This sampler never replaces the pre-launch check for an idle device."""
    interval = 1.5

    def __init__(self, pid):
        self.pid = pid
        self.next_sample = time.monotonic()+self.interval
        self.issue = None

    def sample(self):
        if not self.issue:
            try:
                info = subprocess.run(['npu-smi','info'], capture_output=True, text=True,
                                      timeout=15, check=True)
                status = parse_npu_smi(info.stdout)
                if not exclusive(status, self.pid):
                    self.issue = 'cannot verify exclusive use of NPU 7 ('+status.reason+')'
            except (OSError, subprocess.SubprocessError) as e:
                self.issue = f'failed to sample NPU 7 ({type(e).__name__})'
        self.next_sample = time.monotonic()+self.interval

    def verify(self, code=0, log=None, start=0):
        if self.issue:
            raise RetryGroup(self.issue)
        if code:
            # Only the observed transient device allocation error is retried.
            # Other solver errors and output mismatches remain hard failures.
            log.flush()
            with open(log.name, 'rb') as source:
                source.seek(start)
                if b'error: malloc: 207001' in source.read():
                    raise RetryGroup('device allocation error 207001')


def run_cli(args, log):
    log.flush()
    start = log.tell()
    with subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT) as proc:
        watch = Occupancy(proc.pid)
        deadline = time.monotonic()+600
        try:
            while proc.poll() is None:
                remaining = deadline-time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(args, 600)
                try:
                    proc.wait(timeout=min(remaining, watch.interval))
                except subprocess.TimeoutExpired:
                    watch.sample()
        except BaseException:
            if proc.poll() is None:
                proc.kill()
            raise
        watch.verify(proc.returncode, log, start)
        if proc.returncode:
            raise subprocess.CalledProcessError(proc.returncode, args)


def matched_group(fn, log, reset=None):
    """Repeat the entire pair/block on transient contention, never cherry-pick runs."""
    for attempt in range(4):
        try:
            return fn()
        except RetryGroup as error:
            if reset is not None:
                reset()
            if attempt == 3:
                raise
            message = f'Discarding timing group after {error}. Retrying the complete group.'
            print(message, file=log, flush=True)
            print(message, flush=True)
            time.sleep(2)
