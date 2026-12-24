#!/bin/bash
set -e -o pipefail
cd /home/zhushengrui/cgesvdj-comparison-20261224
trap 'echo $? > recheck.exit' EXIT
while kill -0 500148 2>/dev/null; do
  date -u
  npu-smi info || true
  sleep 20
done > environment-8192.log 2>&1
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export OPENBLAS_NUM_THREADS=16
python3 -u recheck.py > recheck.log 2>&1
{ date -u; npu-smi info; } > environment-after.txt 2>&1
