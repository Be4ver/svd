#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
. /usr/local/Ascend/ascend-toolkit/set_env.sh
python3 tests/record_blocksize_environment.py > logs/blocksize-environment.log 2>&1
python3 tests/compare_blocksize_tradeoff.py \
  --block32-exe ../paco-blocked-jacobi-svd-gram-fused/build-fused/jacobi_svd_main \
  --block64-exe build-fused64/jacobi_svd_main \
  --reference-4096 ../paco-blocked-jacobi-svd-static/artifacts/fair-baseline/sizes-block64/4096/reference_sigma.npy \
  --reference-8192 ../paco-blocked-jacobi-svd-static/artifacts/static-validation/benchmark-8192/reference_sigma.npy \
  --artifacts artifacts/block64-fusion-20261129/blocksize-tradeoff --device 1 --abba-groups 2 \
  > logs/blocksize-tradeoff.log 2>&1
