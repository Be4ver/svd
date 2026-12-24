#!/bin/bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null 2>&1
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/dcmi:$LD_LIBRARY_PATH
export OPENBLAS_NUM_THREADS=4
cd /home/zhushengrui/cgesvdj-opt-20261224/current-tournament
python3 tests/benchmark_retained.py build-local/cgesvdj_main /home/zhushengrui/cgesvdj-comparison-20261224/paco-mixed-only/build/jacobi_svd_main --inputs ../inputs-8192 --output ../local2-relaxed-validation --conditions 10000 --device 0 --basis-steps 3 --band-passes 4 --band-cycle on --local-sweeps 2 --initial-sweeps 0 --pipeline on --tolerance 1e-5 --samples 1
