#!/bin/bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null 2>&1
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/dcmi:$LD_LIBRARY_PATH
export OPENBLAS_NUM_THREADS=4
root=/home/zhushengrui/cgesvdj-opt-20261224
cd "$root"
mkdir -p delivery-validation
exec > >(tee delivery-validation/all.log) 2>&1
npu-smi info > delivery-validation/environment-before.txt
mkdir -p delivery-source
cd delivery-source
tar -xzf ../source-delivery.tgz
python3 tests/source_manifest.py --check || exit 1
cp SOURCE_MANIFEST.json ../delivery-validation/SOURCE_MANIFEST.json
cmake -S . -B build-delivery -DCMAKE_BUILD_TYPE=Release
cmake --build build-delivery -j6 > ../delivery-validation/build.log 2>&1 || exit 1
sha256sum build-delivery/cgesvdj_main /home/zhushengrui/cgesvdj-comparison-20261224/paco-mixed-only/build/jacobi_svd_main | tee ../delivery-validation/binary-sha256.txt
python3 tests/check_delivery.py build-delivery/cgesvdj_main --device 0 --output ../delivery-validation/delivery-smoke.json
echo DELIVERY_SMOKE_RC=$?
python3 tests/check_blocked_extended.py build-delivery/cgesvdj_main --device 0 --output ../delivery-validation/extended.json
echo EXTENDED_RC=$?
python3 tests/benchmark_retained.py build-delivery/cgesvdj_main /home/zhushengrui/cgesvdj-comparison-20261224/paco-mixed-only/build/jacobi_svd_main --inputs ../inputs-8192 --output ../delivery-validation/compare-8192 --device 0 --basis-steps 2 --band-passes 5 --band-cycle on --coarse-sweeps 2 --coarse-hf32 on --initial-sweeps 0 --pipeline on --tolerance 2e-6 --samples 3
echo BENCHMARK_8192_RC=$?
npu-smi info > ../delivery-validation/environment-after.txt
echo FINISHED
