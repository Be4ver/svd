#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
. /usr/local/Ascend/ascend-toolkit/set_env.sh
python3 tests/record_block64_environment.py > logs/block64-environment.log 2>&1
python3 tests/check_auto_block_selection.py --exe build-fused64/jacobi_svd_main \
  --artifacts artifacts/block64-fusion-20261129/auto-selection --device 1 \
  > logs/block64-auto-selection.log 2>&1
python3 tests/benchmark_block64_fusion.py \
  --baseline ../paco-blocked-jacobi-svd-baseline-refined/build-refined-allblocks/jacobi_svd_main \
  --candidate build-fused64/jacobi_svd_main \
  --source-input ../paco-blocked-jacobi-svd/artifacts/benchmark-8192-20261120/input/A_batch.bin \
  --reference-4096 ../paco-blocked-jacobi-svd-static/artifacts/fair-baseline/sizes-block64/4096/reference_sigma.npy \
  --reference-8192 ../paco-blocked-jacobi-svd-static/artifacts/static-validation/benchmark-8192/reference_sigma.npy \
  --reference-manifest-8192 ../paco-blocked-jacobi-svd-static/artifacts/static-validation/benchmark-8192/benchmark.json \
  --artifacts artifacts/block64-fusion-20261129/benchmark --device 1 --abba-groups 2 \
  > logs/block64-benchmark.log 2>&1
