#!/usr/bin/env python3
"""Record toolchain and compare native-baseline build options without launching NPU work."""
import argparse
import json
from pathlib import Path
import subprocess

from verify_shape_support import sha256


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--artifacts', type=Path, required=True)
    args = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    original = root.parent / 'paco-blocked-jacobi-svd'
    builds = dict(baseline=original / 'build-rectangular-qr',
                  candidate=root / 'build-refined-allblocks')

    def normalize(value, build):
        # Object output paths also contain the absolute source root without '/'.
        value = value.replace(str(build), '<BUILD>').replace(str(build).lstrip('/'), '<BUILD>')
        return value.replace(str(build.parent), '<SOURCE>').replace(str(build.parent).lstrip('/'), '<SOURCE>')

    records = {}
    for name, build in builds.items():
        stages = {}
        for stage in ('host', 'preprocess', 'precompile', 'aic_device', 'aiv_device'):
            rel = f'blocked_fused_{stage}-prefix/src/blocked_fused_{stage}-build/compile_commands.json'
            commands = json.loads((build / rel).read_text())
            stages[stage] = dict(path=str(build / rel), sha256=sha256(build / rel),
                commands=commands,
                normalized_commands=[normalize(c['command'], build) for c in commands])
        flags = (build / 'CMakeFiles/jacobi_svd_main.dir/flags.make').read_text()
        link = (build / 'CMakeFiles/jacobi_svd_main.dir/link.txt').read_text()
        records[name] = dict(executable=str(build / 'jacobi_svd_main'),
            executable_sha256=sha256(build / 'jacobi_svd_main'), stages=stages,
            host_flags=flags, normalized_host_flags=normalize(flags, build),
            host_link=link, normalized_host_link=normalize(link, build))
    a, b = records['baseline'], records['candidate']
    equal = {s: a['stages'][s]['normalized_commands'] == b['stages'][s]['normalized_commands']
             for s in a['stages']}
    equal['main_host'] = a['normalized_host_flags'] == b['normalized_host_flags']
    equal['main_link'] = a['normalized_host_link'] == b['normalized_host_link']
    assert all(equal.values()), equal
    cann = Path('/usr/local/Ascend/ascend-toolkit/latest')
    versions = {str(cann / rel): (cann / rel).read_text() for rel in (
        'version.cfg', 'compiler/version.info', 'runtime/version.info')}
    commands = {}
    for label, command in (
        ('host_compiler', ['c++', '--version']),
        ('ascend_compiler', [str(cann / 'tools/ccec_compiler/bin/bisheng'), '--version']),
        ('device_inventory', ['npu-smi', 'info']),
    ):
        run = subprocess.run(command, text=True, capture_output=True, check=True)
        commands[label] = dict(command=command, stdout=run.stdout, stderr=run.stderr)
    result = dict(logical_device=1, physical_device=7, soc='ascend910b3',
        topology='20 AIC + 40 AIV, mixed 1:2 native core-local pipeline',
        timing='ACL kernel event; single full-SVD launch, no profiler',
        equal_after_build_path_normalization=equal, builds=records,
        versions=versions, environment_commands=commands)
    args.artifacts.mkdir(parents=True, exist_ok=True)
    (args.artifacts / 'environment.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(equal_compile_and_link_options=equal,
                         executable_sha256={k: v['executable_sha256'] for k, v in records.items()}), indent=2))


if __name__ == '__main__':
    main()
