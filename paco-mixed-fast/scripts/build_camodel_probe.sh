#!/usr/bin/env bash
# Run after building the Release binaries. Do not preload the ACL hardware runtime.
set -eu
build=$(realpath "${1:?Release build directory required}")
binary="${2:-$build/camodel_probe}"
src=$(realpath "$(dirname "$0")/..")
model="$ASCEND_HOME_PATH/tools/simulator/Ascend910B3/lib"
test -f "$model/libruntime_camodel.so"
export LD_LIBRARY_PATH="$model:$ASCEND_HOME_PATH/lib64"
incs=()
extra=()
# The host computes buffer sizes and launch flags from the same options
# as the device objects. Accept only boolean definitions from this build.
flags="$build/CMakeFiles/jacobi_svd_main.dir/flags.make"
if [[ -f "$flags" ]]; then
  while read -r definition; do
    if [[ "$definition" =~ ^-DSVD_[A-Z0-9_]+=[01]$ ]]; then
      incs+=("$definition")
    fi
  done < <(sed -n 's/^CXX_DEFINES = //p' "$flags" | tr ' ' '\n')
fi
if [[ "${3:-}" == graph ]]; then
  incs+=("-DSVD_CAMODEL_GRAPH=1")
  extra+=("$build/lib/libmp_projection.a" "$build/lib/libmp_vlow.a" "$build/lib/libmp_half_qr.a")
elif [[ "${3:-}" == pairs ]]; then
  pairs=$(realpath "${4:?directory containing built refinement probe}")
  incs+=("-DSVD_CAMODEL_PAIRS=1" "-I$pairs/include/pair_probe")
  extra+=("$pairs/lib/libpair_probe.a")
elif [[ "${3:-}" == rank ]]; then
  ranks=$(realpath "${4:?directory containing built rank probe}")
  incs+=("-DSVD_CAMODEL_RANK=1" "-I$ranks/include/rank_probe")
  extra+=("$ranks/lib/librank_probe.a")
elif [[ "${3:-}" == order ]]; then
  orders=$(realpath "${4:?directory containing built order probe}")
  incs+=("-DSVD_CAMODEL_ORDER=1" "-I$orders/include/order_probe")
  extra+=("$orders/lib/liborder_probe.a")
elif [[ "${3:-}" == gram ]]; then
  grams=$(realpath "${4:?directory containing built Gram probe}")
  incs+=("-DSVD_CAMODEL_GRAM=1" "-I$grams/include/gram_probe")
  extra+=("$grams/lib/libgram_probe.a")
fi
if [[ " ${incs[*]} " == *" -DSVD_SINGLE_PANEL_QR=1 "* ]]; then
  incs+=("-I$build/include/mp_panel_qr")
  extra+=("$build/lib/libmp_panel_qr.a")
fi
if [[ " ${incs[*]} " == *" -DSVD_INPLACE_BASIS_QR=1 "* ]]; then
  incs+=("-I$build/include/mp_basis_qr")
  extra+=("$build/lib/libmp_basis_qr.a")
fi
for lib in blocked_fused mp_projection mp_reorder mp_vlow mp_half_qr mp_micro; do
  incs+=("-I$build/include/$lib")
done
g++ -std=c++17 -O2 -ffunction-sections -fdata-sections -Wl,--gc-sections \
  -I"$ASCEND_HOME_PATH/include" -I"$ASCEND_HOME_PATH/include/experiment/runtime" \
  -I"$ASCEND_HOME_PATH/include/experiment/msprof" -I"$src/src" "${incs[@]}" \
  "$src/tests/camodel_probe.cpp" -o "$binary" \
  "${extra[@]}" \
  "$build/lib/libblocked_fused.a" "$build/lib/libmp_reorder.a" "$build/lib/libmp_micro.a" \
  -L"$model" -L"$ASCEND_HOME_PATH/lib64" -lruntime_camodel -lregister -lerror_manager -lprofapi \
  -lge_common_base -lascendalog -lmmpa -ldl -lascend_dump -lc_sec -pthread
libs=$(ldd "$binary")
grep -F "libruntime_camodel.so => $model/" <<<"$libs"
grep -F "libnpu_drv.so => $model/" <<<"$libs"
if grep -E 'libascend_hal|libruntime\.so|libascendcl|not found' <<<"$libs"; then
  echo "expected only simulator libraries" >&2
  exit 4
fi
