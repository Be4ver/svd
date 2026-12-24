#!/bin/bash
set -e -o pipefail
cd /home/zhushengrui/cgesvdj-comparison-20261224
trap 'echo $? > supervisor.exit' EXIT
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export OPENBLAS_NUM_THREADS=16
date -u > environment.txt
free -h >> environment.txt
npu-smi info >> environment.txt || true
cmake -S paco-mixed-only -B paco-mixed-only/build -DCMAKE_BUILD_TYPE=Release > baseline-build.log 2>&1
cmake --build paco-mixed-only/build -j4 >> baseline-build.log 2>&1
python3 -m unittest discover -s cgesvdj/tests -p test_benchmark_compare.py -v > benchmark-unit.log 2>&1
python3 -u cgesvdj/tests/benchmark_compare.py /home/zhushengrui/cgesvdj-20261224.Uj4K0c/cgesvdj/build-final/cgesvdj_main paco-mixed-only/build/jacobi_svd_main --device 1 --sizes 64 512 4096 8192 --conditions 100 10000 --output results --work-dir /home/zhushengrui > benchmark.log 2>&1
