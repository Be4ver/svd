"""Normalize platform newlines when displaying the selected source changes."""
from pathlib import Path
import difflib
import json
import tarfile

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
verification = json.loads((OUT / 'final-order8-verification.json').read_text())
manifest = json.loads((OUT / 'order8-final-source-sha256.json').read_text())
chunks = []
with tarfile.open(ROOT / verification['backups']['local']) as archive:
    members = {m.name:m for m in archive.getmembers()}
    for name in manifest:
        if name == 'benchmark_batchedgesvdj_csv.py':
            continue
        old = archive.extractfile(members[name]).read().decode('utf-8') if name in members else ''
        new = (OUT / 'order8-final-source' / name).read_text(encoding='utf-8')
        # The original Windows checkout includes CRCRLF in several files.
        # Collapse each CR*LF to one LF for readable textual comparison.
        import re
        normalize = lambda text: [line+'\n' for line in re.sub(r'\r+\n', '\n', text).splitlines()]
        chunks.extend(difflib.unified_diff(normalize(old), normalize(new),
            fromfile='before/'+name, tofile='after/'+name))
(OUT / 'selected-source-changes.diff').write_text(''.join(chunks), encoding='utf-8')
print(f'Wrote {len(chunks)} diff lines')
