#!/usr/bin/env bash
# Build an isolated diagnostic copy of the original V_low. The only edit
# permits --profile-stage3 on FP16. Performance comparisons use unedited builds.
set -euo pipefail
if [[ $# -ne 2 || ! -f "$1/src/main.cpp" || -e "$2" ]]; then
    echo "Usage: bash scripts/build_baseline_diag.sh path/to/paco-mixed-vlow new_directory" >&2
    exit 1
fi
mkdir -p "$2/source"
cp -R "$1/CMakeLists.txt" "$1/src" "$1/tests" "$2/source"
python3 - "$2/source/src/main.cpp" <<'PY'
from pathlib import Path
import re
import sys
p=Path(sys.argv[1])
s,n=re.subn(rb'    if\(c.profileStage3 && c.precision=="fp16"\)\r?\n'
            rb'        throw std::runtime_error\("--profile-stage3 requires an FP32-capable precision"\);\r?\n',
            b'',p.read_bytes())
if n!=1:
    raise RuntimeError('unexpected baseline revision')
p.write_bytes(s)
PY
cmake -S "$2/source" -B "$2/build" -DCMAKE_BUILD_TYPE=Release -DSVD_PROFILE_STAGE3=ON
cmake --build "$2/build" --target jacobi_svd_main -j8
