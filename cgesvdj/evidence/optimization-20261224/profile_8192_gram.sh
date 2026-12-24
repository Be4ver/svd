#!/bin/bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null 2>&1
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/dcmi:$LD_LIBRARY_PATH
cd /home/zhushengrui/cgesvdj-opt-20261224
mkdir -p op-private
chmod 700 op-private
timeout -k 10s 180s msprof op --application="$PWD/cgesvdj-cache 0 8192 8192 $PWD/inputs-8192/complex-8192-cond10000 $PWD/profile-8192-gram-out --block 32 --basis-steps 0 --max-sweeps 0 --tolerance 0.9 --refresh off --skip-unchanged off --compute-u off --compute-vh off" --output=$PWD/op-private/profile-8192-gram --replay-mode=application --warm-up=0 --launch-count=1 --aic-metrics=PipeUtilization > profile-8192-gram.log 2>&1
rc=$?
cat profile-8192-gram.log
echo RC=$rc
exit $rc
