#!/bin/bash
set -euo pipefail
exe=${PACO_BIN:?Set PACO_BIN to the jacobi_svd_main binary}
for id in 2292 2337 2232 2277 2247 2262 2307 2322 2172 2217 2187 2202 2112 2157 2127 2142; do
 n=$((8 * (1 + (id - 2112) / 60)))
 for precision in mixed fp32-iter plain half; do
    args="--precision $precision"
    if [ $precision = plain ]; then args="--precision fp32-iter --omit-seed"; fi
    if [ $precision = half ]; then args="--precision mixed --no-refresh"; fi
    d=paco/$id/$precision
    if test -s "$d/metrics.json"; then continue; fi
    mkdir -p $d
    "$exe" 1 $n $n 1 40 200 --input-dir data/i$id --output-dir $d --compute-u --repeat 13 --tol 1.1920929e-7 $args >$d/run.log 2>&1
    tail -1 $d/run.log
 done
done
