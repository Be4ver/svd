#!/bin/bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null 2>&1
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/dcmi:$LD_LIBRARY_PATH
export OPENBLAS_NUM_THREADS=4
cd /home/zhushengrui/cgesvdj-opt-20261224/delivery-source
python3 tests/profile_op.py --output ../delivery-validation/profile-8192 --timeout 600 -- build-delivery/cgesvdj_main 0 8192 8192 ../inputs-8192/complex-8192-cond10000 ../delivery-validation/profile-out-8192 --block 32 --basis-steps 2 --band-passes 5 --band-cycle on --coarse-sweeps 2 --coarse-hf32 on --initial-sweeps 0 --pipeline on --tolerance 2e-6 --compute-u off --compute-vh off
echo PROFILE_8192_RC=$?
npu-smi info > ../delivery-validation/environment-after-profile8192.txt
