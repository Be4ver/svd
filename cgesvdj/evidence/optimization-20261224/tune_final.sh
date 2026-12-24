#!/bin/bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null 2>&1
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/dcmi:$LD_LIBRARY_PATH
cd /home/zhushengrui/cgesvdj-opt-20261224
for setting in '2 4 1e-6' '4 4 1e-6' '3 0 1e-6' '3 8 1e-6' '3 4 4e-6' '3 4 1e-5'; do
 set -- $setting; basis=$1; band=$2; tol=$3
 echo START basis=$basis band=$band tol=$tol
 timeout -k 10s 150s current-tournament/build-fused/cgesvdj_main 0 8192 8192 inputs-8192/complex-8192-cond10000 tune-final-$basis-$band-$tol --pipeline on --block 32 --basis-steps $basis --band-passes $band --initial-sweeps 0 --tolerance $tol --repeat 1 --compute-u off --compute-vh off
 echo RC=$?
done