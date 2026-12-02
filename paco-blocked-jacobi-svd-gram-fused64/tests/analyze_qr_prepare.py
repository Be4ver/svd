#!/usr/bin/env python3
"""Attribute saved QR preparation event intervals to their six device tasks."""
import argparse
import csv
from decimal import Decimal
import json
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--artifacts', type=Path, default=Path('artifacts/jacobi128-20261126'))
root = p.parse_args().artifacts
tasks = list(csv.DictReader((root / 'profile-op-summary.csv').open()))
calls = [call for call in json.loads((root / 'profile-comparison.json').read_text())
         if call['label'] == 'tall_qr8']
names = ('input_maxabs', 'normalize_pack', 'transpose_input', 'batch_qr',
         'transpose_r', 'extract_r')
op_names = ('blocked_rect_vector', 'blocked_rect_vector', 'blocked_rect_cube',
            'blocked_batch_qr', 'blocked_rect_cube', 'blocked_rect_vector')
records = []
i = 0
while i < len(tasks):
    selected = tasks[i:i + 6]
    if tuple(row['Op Name'] for row in selected) != op_names:
        i += 1
        continue
    durations = [Decimal(row['Task Duration(us)']) / 1000 for row in selected]
    starts = [Decimal(row['Task Start Time(us)'].strip()) for row in selected]
    span = (starts[-1] - starts[0]) / 1000 + durations[-1]
    record = dict(
        kind='capture' if not records else 'timed', round=len(records) - 1,
        task_ids=[row['Task ID'] for row in selected],
        stage_ms=dict(zip(names, map(float, durations))),
        sum_task_ms=float(sum(durations)), span_ms=float(span),
        gaps_between_tasks_ms=float(span - sum(durations)))
    assert record['gaps_between_tasks_ms'] >= 0
    if records:
        call = calls[len(records) - 1]
        assert call['round'] == record['round']
        record['event_prepare_ms'] = call['first_ms']
        record['outside_tasks_ms'] = call['first_ms'] - float(sum(durations))
        assert -0.001 < record['outside_tasks_ms'] < 0.2
    records.append(record)
    i += 6
assert len(records) == len(calls) + 1 == 7
summary = dict(
    source='Separate profiler experiment, not the 140 unprofiled samples with 2.87673 ms median.',
    records=records,
    timed_stage_ranges_ms={name: dict(min=min(r['stage_ms'][name] for r in records[1:]),
                                     max=max(r['stage_ms'][name] for r in records[1:]))
                           for name in names})
(root / 'qr-prepare-breakdown.json').write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
