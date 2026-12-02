#!/usr/bin/env python3
"""Bundle small block64 evidence and inventory large server-only outputs."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive', type=Path, required=True)
    a = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    records = root / 'artifacts/block64-fusion-20261129'
    paths = list(records.rglob('*')) + list((root / 'logs').glob('*'))
    included, server_only = {}, []
    small_suffixes = {'.json', '.log', '.txt', '.md', '.py', '.cpp', '.sh', '.csv', '.npy'}
    for path in sorted(set(paths)):
        if not path.is_file() or path.name == 'evidence-manifest.json' or '__pycache__' in path.parts:
            continue
        if path.name == 'block64-package.log':
            continue
        if path.name.endswith(('.tar.gz', '.tgz', '.zip')):
            continue
        size = path.stat().st_size
        rel = path.relative_to(root).as_posix()
        metadata = dict(bytes=size, sha256=sha(path))
        if path.suffix in small_suffixes and size <= 8 * 1024 * 1024:
            included[rel] = metadata
        elif path.suffix in {'.bin', '.npy'} or size > 8 * 1024 * 1024:
            server_only.append(dict(relative_path=rel, server_path=str(path), **metadata))
    manifest = records / 'evidence-manifest.json'
    manifest.write_text(json.dumps(dict(server_root=str(root), included=included,
        server_only=server_only, note='Large matrices, outputs and device binaries remain on the server; SHA256 recorded.'),
        indent=2) + '\n')
    a.archive.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(a.archive, 'w:gz') as tar:
        for rel in included:
            tar.add(root / rel, arcname=rel)
        tar.add(manifest, arcname=manifest.relative_to(root).as_posix())
    print(json.dumps(dict(included=len(included), server_only=len(server_only),
                          archive_bytes=a.archive.stat().st_size), indent=2))


if __name__ == '__main__':
    main()
