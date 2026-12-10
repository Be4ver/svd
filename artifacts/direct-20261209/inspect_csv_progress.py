"""Read the local benchmark log without opening a second SSH connection."""
from pathlib import Path
import csv
import json
import math

OUT = Path(__file__).resolve().parent
with (OUT / 'baseline-table.csv').open(encoding='utf-8-sig', newline='') as f:
    baseline = {r['case_id']: r['input_sha256'] for r in csv.DictReader(f)}
lines = (OUT / 'final-csv-benchmark-order8-selected.log').read_text(encoding='utf-8').splitlines()
rows = [json.loads(line) for line in lines if line.startswith('{') and line.endswith('}')]
rows = [r for r in rows if 'case_id' in r]
assert len(rows) == len({r['case_id'] for r in rows})
matched = 0
for row in rows:
    if row['case_id'] in baseline:
        assert row['input_sha256'] == baseline[row['case_id']]
        matched += 1
    for mode in ('withU', 'noU'):
        assert row['status'][mode] == 'measured' and row[f'{mode}_converged']
        assert row[f'{mode}_completed_matrices'] == row['batch']
        samples = row[f'{mode}_samples_ms']
        assert len(samples) == 10 and all(math.isfinite(x) and x > 0 for x in samples)
        assert math.isclose(row[f'{mode}_ms'], min(samples), rel_tol=1e-9)
summary = dict(completed_cases=len(rows), completed_modes=2 * len(rows),
    all_completed_modes_converged=True, timing_samples_audited=20 * len(rows),
    step0_inputs_matched=matched,
    latest={k:rows[-1][k] for k in ('case_id', 'm', 'n', 'batch', 'cond')} if rows else None,
    progress=next((line for line in reversed(lines) if line.startswith('[')), None))
(OUT / 'csv-progress.json').write_text(json.dumps(summary, indent=2) + '\n')
print(json.dumps(summary))
