#!/usr/bin/env python3
"""Package native block16/32 comparison evidence and hash retained raw outputs."""
import argparse
import json
from pathlib import Path
import tarfile

from verify_shape_support import sha256


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive', type=Path, required=True)
    args = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    records = root / 'artifacts/allblocks-refinement-20261129'
    files = list(records.rglob('*'))
    files += list((root / 'artifacts/block16-baseline-20261129').rglob('*'))
    files += list((root / 'logs').glob('allblocks-*'))
    files += list((root / 'logs').glob('block16-baseline*'))
    included, server_only = {}, []
    for path in sorted(set(files)):
        if not path.is_file() or path.name == 'evidence-manifest.json' or '__pycache__' in path.parts:
            continue
        rel, size = path.relative_to(root).as_posix(), path.stat().st_size
        record = dict(bytes=size, sha256=sha256(path))
        small_record = path.suffix in {'.json', '.log', '.txt', '.md', '.cpp', '.py', '.csv', '.npy'} and size <= 8 * 1024**2
        input_matrix = path.name == 'A_batch.bin' and path.parent.name == 'input'
        small_binary = path.suffix == '.bin' and size <= 1024**2
        if small_record or input_matrix or small_binary:
            included[rel] = record
        else:
            server_only.append(dict(relative_path=rel, server_path=str(path), **record))
    manifest = records / 'evidence-manifest.json'
    manifest.write_text(json.dumps(dict(server_root=str(root), included=included,
        server_only=server_only, note='Inputs and small records synchronized locally; large raw outputs retained and hashed on server.'), indent=2) + '\n')
    with tarfile.open(args.archive, 'w:gz') as archive:
        for rel in included:
            archive.add(root / rel, arcname=rel)
        archive.add(manifest, arcname=manifest.relative_to(root).as_posix())
    print(json.dumps(dict(included=len(included), server_only=len(server_only),
                         archive_bytes=args.archive.stat().st_size)))


if __name__ == '__main__':
    main()
