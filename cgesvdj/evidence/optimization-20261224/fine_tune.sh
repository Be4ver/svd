#!/bin/bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null 2>&1
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/dcmi:$LD_LIBRARY_PATH
cd /home/zhushengrui/cgesvdj-opt-20261224
python3 -u current-tournament/tests/fine_tune.py
