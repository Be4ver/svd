#!/usr/bin/env python3
"""Record production/diagnostic binary and protected baseline hashes."""
import hashlib
import json
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    root = Path(__file__).resolve().parents[1]
    paths = {
        'block64_fused_release': root / 'build-fused64/jacobi_svd_main',
        'block64_fused_profile': root / 'build-profile64/jacobi_svd_main',
        'block32_fused_release': root.parent / 'paco-blocked-jacobi-svd-gram-fused/build-fused/jacobi_svd_main',
        'block32_legacy_profile': root.parent / 'paco-blocked-jacobi-svd-gram-fused/build-profile-legacy/jacobi_svd_main',
        'refined_baseline_release': root.parent / 'paco-blocked-jacobi-svd-baseline-refined/build-refined-allblocks/jacobi_svd_main',
        'original_fastest_release': root.parent / 'paco-blocked-jacobi-svd/build-rectangular-qr/jacobi_svd_main',
    }
    result = {name: dict(path=str(path), sha256=digest(path)) for name, path in paths.items()}
    result['expected_sha256'] = {
        'block64_fused_release': '691b5ecbd3b31dedc5a9662b14bff32a34598ca071588c638c2f5e88a0c85b38',
        'block32_fused_release': 'b401d5de72fc9b2e86b964d26fff6e6e0f01fef368ffb9c4df6d6f6cbd925fd5',
        'refined_baseline_release': 'c45d7510b986dced07bc5e675e3209c50cd77d5099529dc3967ac81b1443a56f',
        'original_fastest_release': '7b7f80a49b1c6105bf552af589331b191f91a98e46cd4e6e076e3d3173f33781',
    }
    assert all(result[k]['sha256'] == v for k, v in result['expected_sha256'].items())
    out = root / 'artifacts/block64-fusion-20261129'
    (out / 'binary-manifest.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
