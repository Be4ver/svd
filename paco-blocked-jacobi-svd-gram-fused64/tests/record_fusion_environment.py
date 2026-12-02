#!/usr/bin/env python3
"""Capture comparable legacy/fused compiler flags, binaries and toolchain."""
import argparse
import json
from pathlib import Path
import re
import subprocess
from verify_shape_support import sha256

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--artifacts',type=Path,required=True)
a=p.parse_args()
r=Path(__file__).resolve().parents[1]
old=r.parent/'paco-blocked-jacobi-svd-baseline-refined'
records={}
for name,b in [('legacy',old/'build-refined-allblocks'),('fused',r/'build-fused')]:
    def norm(s):
        for x,y in [(str(b),'<BUILD>'),(str(b).lstrip('/'),'<BUILD>'),(str(b.parent),'<SOURCE>'),(str(b.parent).lstrip('/'),'<SOURCE>')]:s=s.replace(x,y)
        s=re.sub(r'-DSVD_(?:FUSE_GRAM_REFINEMENT|PROFILE_GRAM_REFINEMENT)=[01]\s*','',s)
        return ' '.join(s.split())
    stages={}
    for stage in ['host','preprocess','precompile','aic_device','aiv_device']:
        path=b/f'blocked_fused_{stage}-prefix/src/blocked_fused_{stage}-build/compile_commands.json'
        cmds=json.loads(path.read_text())
        stages[stage]=dict(path=str(path),commands=cmds,normalized=[norm(c['command']) for c in cmds])
    flags=(b/'CMakeFiles/jacobi_svd_main.dir/flags.make').read_text()
    link=(b/'CMakeFiles/jacobi_svd_main.dir/link.txt').read_text()
    records[name]=dict(executable=str(b/'jacobi_svd_main'),sha256=sha256(b/'jacobi_svd_main'),stages=stages,
        host_flags=flags,host_link=link,normalized_host_flags=norm(flags),normalized_host_link=norm(link))
same={s:records['legacy']['stages'][s]['normalized']==records['fused']['stages'][s]['normalized'] for s in records['legacy']['stages']}
same.update({k:records['legacy']['normalized_'+k]==records['fused']['normalized_'+k] for k in ['host_flags','host_link']})
assert all(same.values()),same
cann=Path('/usr/local/Ascend/ascend-toolkit/latest')
versions={f:(cann/f).read_text() for f in ['version.cfg','compiler/version.info','runtime/version.info']}
inventory=subprocess.check_output(['npu-smi','info'],text=True)
result=dict(builds=records,equal_options_except_explicit_feature_macros=same,
    excluded_feature_macros=['SVD_FUSE_GRAM_REFINEMENT','SVD_PROFILE_GRAM_REFINEMENT'],
    logical_device=1,physical_device=7,topology='20 AIC + 40 AIV',versions=versions,inventory=inventory,
    timing='ACL event, one complete SVD per process, profiling disabled')
a.artifacts.mkdir(parents=True,exist_ok=True)
(a.artifacts/'environment.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(dict(equal_flags=same,binaries={k:v['sha256'] for k,v in records.items()}),indent=2))
