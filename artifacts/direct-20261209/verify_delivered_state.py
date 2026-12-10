"""Check the installed identities after the full CSV run has exited."""
from pathlib import Path
import hashlib
import json
import subprocess

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
expected = json.loads((OUT / 'order8-final-source-sha256.json').read_text())
verification = json.loads((OUT / 'final-order8-verification.json').read_text())
audit = json.loads((OUT / 'csv-audit.json').read_text())
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
local = {n:sha(ROOT/n if n == 'benchmark_batchedgesvdj_csv.py' else ROOT/'BatchedGesvdj'/n) for n in expected}
assert local == expected == verification['sources']['local']
assert sha(ROOT/'svd_cases_filled.csv') == audit['after_sha256']
assert sha(ROOT/audit['report']) == audit['report_sha256']
code = '''
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json
names = json.loads(NAMES)
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
roots = {'candidate': Path('/tmp/bgesvdj_direct_20261210_order8_task3'),
    'production': Path('/home/zhushengrui/project/BatchedGesvdj')}
print(json.dumps({'checked_at_utc': datetime.now(timezone.utc).isoformat(),
    'sources':{k:{n:sha(root/n) for n in names} for k,root in roots.items()},
    'binaries':{k:sha(root/'build/batched_gesvdj_main') for k,root in roots.items()},
    'baseline_sha256':sha(Path('/tmp/batched_gesvdj_20261209_base_main')),
    'csv_sha256':sha(Path('/dev/shm/bgesvdj_csv_20261210_195210_116d0664/svd_cases_filled.csv')),
    'report_sha256':sha(Path('/dev/shm/bgesvdj_csv_20261210_195210_116d0664/run/benchmark_report.json'))}))
'''.replace('NAMES', repr(json.dumps(list(expected))))
r = subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','server','python3 -'],
    input=code, text=True, capture_output=True, encoding='utf-8', check=True, timeout=120)
data = json.loads(r.stdout)
assert all(m == expected for m in data['sources'].values())
assert all(v == audit['candidate_sha256'] for v in data['binaries'].values())
assert data['baseline_sha256'] == verification['binaries']['baseline']
assert data['csv_sha256'] == audit['after_sha256']
assert data['report_sha256'] == audit['report_sha256']
data.update(matched_source_files=len(expected), completed_csv_modes=audit['modes'],
    all_modes_converged=audit['all_modes_converged'], sources={'all_match_manifest':True})
(OUT/'delivered-state-verification.json').write_text(json.dumps(data, indent=2)+'\n')
print(json.dumps(data, indent=2))
