#!/bin/bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null 2>&1
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/dcmi:$LD_LIBRARY_PATH
export OPENBLAS_NUM_THREADS=4
cd /home/zhushengrui/cgesvdj-opt-20261224/current-tournament
python3 tests/benchmark_retained.py build-delivery/cgesvdj_main /home/zhushengrui/cgesvdj-comparison-20261224/paco-mixed-only/build/jacobi_svd_main --inputs ../inputs-8192 --output ../coarse3e6-validation --conditions 10000 --device 0 --basis-steps 2 --band-passes 4 --band-cycle on --coarse-sweeps 2 --coarse-hf32 on --initial-sweeps 0 --pipeline on --tolerance 3e-6 --samples 1
