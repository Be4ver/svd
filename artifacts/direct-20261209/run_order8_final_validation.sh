#!/bin/bash
set -eo pipefail
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver:${LD_LIBRARY_PATH:-}
export OPENBLAS_NUM_THREADS=1
candidate=/tmp/bgesvdj_direct_20261210_order8_task3
cd "$candidate"
test -f /tmp/bgesvdj_order8_task3_gate.PASS
test "$(sha256sum build/batched_gesvdj_main | cut -d' ' -f1)" = 3d0f7f024b3d1cd076272a6e61010e9617adf822c299ba503d07de5e987b109a
cp -p build/batched_gesvdj_main build/batched_gesvdj_experiment_measured
cp -p main.cpp main_experiment_measured.cpp.saved
tar -xzf /tmp/order8-final-upload.tgz
python3 - <<'PY'
from pathlib import Path
import hashlib, json
expected = json.loads(Path('/tmp/order8-final-source-sha256.json').read_text())
for name, value in expected.items():
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == value, name
original = json.loads(Path('/tmp/order8-task3-persistent-source-sha256.json').read_text())
for name in ('small_path_contract.hpp', 'small_rotation.hpp', 'small_vector.hpp'):
    assert expected[name] == original[name], name
PY
/usr/bin/c++ -O3 -DNDEBUG -std=gnu++17 \
    -I/usr/local/Ascend/ascend-toolkit/latest/include -I"$candidate" \
    -I"$candidate/build/include/batched_gesvdj_kernel" \
    -I/usr/local/Ascend/ascend-toolkit/latest/compiler/tikcpp/tikcfw \
    main.cpp build/lib/libbatched_gesvdj_kernel.a \
    -o build/batched_gesvdj_main \
    -L/usr/local/Ascend/ascend-toolkit/latest/lib64 \
    -lascendcl -lruntime -lregister -lerror_manager -lprofapi -lge_common_base \
    -lascendalog -lmmpa -ldl -lascend_dump -lc_sec
sha256sum build/batched_gesvdj_main
if build/batched_gesvdj_main 8 8 1 --order8-policy 4 > /tmp/bgesvdj_order8_final_rejected_policy.log 2>&1; then
    echo 'ERROR: rejected tail32 was accepted'; exit 1
fi
grep -F 'order8 policy must be 0..3' /tmp/bgesvdj_order8_final_rejected_policy.log
python3 -m unittest discover -s tests -p 'test_*.py' > /tmp/bgesvdj_order8_final_unittest.log 2>&1
cat /tmp/bgesvdj_order8_final_unittest.log
python3 tests/npu_edge_cases.py --candidate build/batched_gesvdj_main --artifacts /tmp/bgesvdj_order8_final_edges --device 0
python3 tests/compact_small_validation.py edges --exe build/batched_gesvdj_main --root /tmp/bgesvdj_order8_final_compact
python3 tests/validate_high_kappa.py --candidate build/batched_gesvdj_main --artifacts /tmp/bgesvdj_order8_final_highk --device 0 --batch 16
touch /tmp/bgesvdj_order8_final_validation.PASS
echo FINAL_VALIDATION_PASS
