#!/usr/bin/env python3
"""Compare block64 build flags after removing the explicit fusion feature macro."""
import json
from pathlib import Path
import re
import subprocess

from verify_shape_support import sha256


def norm(s, build):
    for x, y in ((str(build), '<BUILD>'), (str(build).lstrip('/'), '<BUILD>'),
                 (str(build.parent), '<SOURCE>'), (str(build.parent).lstrip('/'), '<SOURCE>')):
        s = s.replace(x, y)
    s = re.sub(r'-DSVD_(?:FUSE_GRAM_REFINEMENT|PROFILE_GRAM_REFINEMENT)=[01]\s*', '', s)
    return ' '.join(s.split())


def main():
    root = Path(__file__).resolve().parents[1]
    previous = root.parent / 'paco-blocked-jacobi-svd-baseline-refined/build-refined-allblocks'
    current = root / 'build-fused64'
    builds = {'legacy': previous, 'fused64': current}
    records = {}
    for name, build in builds.items():
        stages = {}
        for stage in ('host', 'preprocess', 'precompile', 'aic_device', 'aiv_device'):
            path = build / f'blocked_fused_{stage}-prefix/src/blocked_fused_{stage}-build/compile_commands.json'
            cmds = json.loads(path.read_text())
            stages[stage] = [norm(c['command'], build) for c in cmds]
        flags = (build / 'CMakeFiles/jacobi_svd_main.dir/flags.make').read_text()
        link = (build / 'CMakeFiles/jacobi_svd_main.dir/link.txt').read_text()
        records[name] = dict(executable=str(build / 'jacobi_svd_main'),
            executable_sha256=sha256(build / 'jacobi_svd_main'), stages=stages,
            host_flags=norm(flags, build), host_link=norm(link, build))
    equal = {stage: records['legacy']['stages'][stage] == records['fused64']['stages'][stage]
             for stage in records['legacy']['stages']}
    equal['host_flags'] = records['legacy']['host_flags'] == records['fused64']['host_flags']
    equal['host_link'] = records['legacy']['host_link'] == records['fused64']['host_link']
    assert all(equal.values()), equal
    cann = Path('/usr/local/Ascend/ascend-toolkit/latest')
    versions = {f: (cann / f).read_text() for f in
                ('version.cfg', 'compiler/version.info', 'runtime/version.info')}
    inventory = subprocess.check_output(['npu-smi', 'info'], text=True)
    result = dict(equal_options_except_fusion_macro=equal, excluded_macro='SVD_FUSE_GRAM_REFINEMENT',
                  builds=records, versions=versions, logical_device=1, physical_device=7,
                  topology='20 AIC + 40 AIV', inventory=inventory,
                  timing='ACL kernel event, no profiler, one complete SVD per process')
    out = root / 'artifacts/block64-fusion-20261129'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'environment.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(equal_flags=equal, binaries={k: v['executable_sha256'] for k, v in records.items()}),
                     indent=2))


if __name__ == '__main__':
    main()
