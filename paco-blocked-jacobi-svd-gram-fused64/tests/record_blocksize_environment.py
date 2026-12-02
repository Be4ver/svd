#!/usr/bin/env python3
"""Check normalized compiler/link options for explicit block32 vs block64."""
import json
from pathlib import Path

from verify_shape_support import sha256


def normalized(text, build):
    for prefix, value in ((str(build), '<BUILD>'), (str(build).lstrip('/'), '<BUILD>'),
                          (str(build.parent), '<SOURCE>'), (str(build.parent).lstrip('/'), '<SOURCE>')):
        text = text.replace(prefix, value)
    return ' '.join(text.split())


def main():
    root = Path(__file__).resolve().parents[1]
    builds = {32: root.parent / 'paco-blocked-jacobi-svd-gram-fused/build-fused',
              64: root / 'build-fused64'}
    records = {}
    for block, build in builds.items():
        stages = {}
        for stage in ('host', 'preprocess', 'precompile', 'aic_device', 'aiv_device'):
            path = build / f'blocked_fused_{stage}-prefix/src/blocked_fused_{stage}-build/compile_commands.json'
            stages[stage] = [normalized(c['command'], build) for c in json.loads(path.read_text())]
        flags = normalized((build / 'CMakeFiles/jacobi_svd_main.dir/flags.make').read_text(), build)
        link = normalized((build / 'CMakeFiles/jacobi_svd_main.dir/link.txt').read_text(), build)
        records[str(block)] = dict(executable=str(build / 'jacobi_svd_main'),
            executable_sha256=sha256(build / 'jacobi_svd_main'), stages=stages,
            host_flags=flags, host_link=link)
    equal = {stage: records['32']['stages'][stage] == records['64']['stages'][stage]
             for stage in records['32']['stages']}
    equal['host_flags'] = records['32']['host_flags'] == records['64']['host_flags']
    equal['host_link'] = records['32']['host_link'] == records['64']['host_link']
    assert all(equal.values()), equal
    cann = Path('/usr/local/Ascend/ascend-toolkit/latest')
    result = dict(blocks=records, equal_normalized_build_options=equal,
                  cann_versions={f: (cann / f).read_text() for f in
                                 ('version.cfg', 'compiler/version.info', 'runtime/version.info')},
                  device='Ascend 910B3 logical 1 / physical 7')
    out = root / 'artifacts/block64-fusion-20261129'
    (out / 'blocksize-environment.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(equal, indent=2))


if __name__ == '__main__':
    main()
