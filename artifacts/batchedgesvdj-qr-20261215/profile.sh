#!/bin/bash
set -e
./final/replay <<'TASKS'
16 16 64 --device 1 --compute-u --input-dir data/i2223 --output-dir data/pr16 --repeat 6
24 24 2048 --device 1 --compute-u --input-dir data/i2243 --output-dir data/pr24 --repeat 6
32 32 2048 --device 1 --compute-u --input-dir data/i2303 --output-dir data/pr32 --repeat 6
32 32 512 --device 1 --compute-u --input-dir data/i2346 --output-dir data/pr32k --repeat 6
TASKS
