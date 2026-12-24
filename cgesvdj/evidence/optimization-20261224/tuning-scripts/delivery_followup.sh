#!/bin/bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null 2>&1
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/dcmi:$LD_LIBRARY_PATH
export OPENBLAS_NUM_THREADS=4
root=/home/zhushengrui/cgesvdj-opt-20261224
while kill -0 1018131 2>/dev/null; do sleep 10; done
cd "$root/delivery-source"
exec > >(tee ../delivery-validation/followup.log) 2>&1
python3 tests/benchmark_retained.py build-delivery/cgesvdj_main /home/zhushengrui/cgesvdj-comparison-20261224/paco-mixed-only/build/jacobi_svd_main --inputs ../inputs-4096 --output ../delivery-validation/compare-4096 --device 0 --basis-steps 2 --band-passes 5 --band-cycle on --coarse-sweeps 2 --coarse-hf32 on --initial-sweeps 0 --pipeline on --tolerance 2e-6 --samples 3
echo BENCHMARK_4096_RC=$?
python3 tests/benchmark_compare.py build-delivery/cgesvdj_main /home/zhushengrui/cgesvdj-comparison-20261224/paco-mixed-only/build/jacobi_svd_main --sizes 64 --device 0 --complex-block 0 --output ../delivery-validation/compare-64
echo BENCHMARK_64_RC=$?
python3 tests/profile_op.py --output ../delivery-validation/profile-4096 --timeout 600 -- build-delivery/cgesvdj_main 0 4096 4096 ../inputs-4096/complex-4096-cond10000 ../delivery-validation/profile-out-4096 --block 32 --basis-steps 2 --band-passes 5 --band-cycle on --coarse-sweeps 2 --coarse-hf32 on --initial-sweeps 0 --pipeline on --tolerance 2e-6 --compute-u off --compute-vh off
echo PROFILE_4096_RC=$?
npu-smi info > ../delivery-validation/environment-after-followup.txt
echo FINISHED
