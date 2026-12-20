#!/usr/bin/env bash
# Link the already-built batch device objects to the CPU model, never to ACL.
set -eu
src=$(realpath "$(dirname "$0")/..")
build=$(realpath "$1")
binary="$2"
model="$ASCEND_HOME_PATH/tools/simulator/Ascend910B3/lib"
test -f "$model/libruntime_camodel.so"
export LD_LIBRARY_PATH="$model:$ASCEND_HOME_PATH/lib64"
g++ -std=c++17 -O2 -ffunction-sections -fdata-sections -Wl,--gc-sections \
  -I"$ASCEND_HOME_PATH/include" -I"$ASCEND_HOME_PATH/include/experiment/runtime" \
  -I"$ASCEND_HOME_PATH/include/experiment/msprof" -I"$src" \
  -I"$build/include/batched_gesvdj_kernel" -I"$build/include/batched_gesvdj_square_kernel" \
  "$src/tests/camodel_tail.cpp" -o "$binary" \
  "$build/lib/libbatched_gesvdj_kernel.a" "$build/lib/libbatched_gesvdj_square_kernel.a" \
  -L"$model" -L"$ASCEND_HOME_PATH/lib64" -lruntime_camodel -lregister -lerror_manager -lprofapi \
  -lge_common_base -lascendalog -lmmpa -ldl -lascend_dump -lc_sec -pthread
libs=$(ldd "$binary")
grep -F "libruntime_camodel.so => $model/" <<<"$libs"
grep -F "libnpu_drv.so => $model/" <<<"$libs"
if grep -E 'libascend_hal|libruntime\.so|libascendcl|not found' <<<"$libs"; then
    echo "expected only simulator libraries" >&2
    exit 1
fi
