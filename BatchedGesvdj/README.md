# BatchedGesvdj

FP32 batched SVD for Ascend 910B3, supporting `1 <= m,n <= 32` and arbitrary positive batch sizes. The implementation targets CANN 8.2.RC1. It returns singular values and `Vt`, and optionally `Q` and `Q_order`.

## Build and validate

Run on the 910B3 server with device 0:

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver:$LD_LIBRARY_PATH
cmake -S BatchedGesvdj -B BatchedGesvdj/build -DCMAKE_BUILD_TYPE=Release
cmake --build BatchedGesvdj/build --parallel 8
python3 -m unittest discover -s BatchedGesvdj/tests -p 'test_*.py'
python3 BatchedGesvdj/tests/npu_edge_cases.py --candidate BatchedGesvdj/build/batched_gesvdj_main --artifacts /tmp/bgesvdj_edge_check --device 0
python3 BatchedGesvdj/tests/validate_high_kappa.py --candidate BatchedGesvdj/build/batched_gesvdj_main --artifacts /tmp/bgesvdj_highk --device 0 --batch 16
```

## GPU comparison CSV

The repository-root `svd_cases_filled.csv` includes the GPU timings and four BatchedGesvdj columns for supported FP32 cases: NPU time and GPU/NPU speedup with and without U. The root `benchmark_batchedgesvdj_csv.py` runs these cases on `server` using `gen_matrix_batch.py` and the selected remote executable. It uses three warmups and ten timed samples, records the minimum event time, and updates the CSV only after all supported cases finish.

```bash
python benchmark_batchedgesvdj_csv.py --dry-run
python benchmark_batchedgesvdj_csv.py --candidate /path/to/batched_gesvdj_main
```

The recorded inputs are regenerated from each row's dimensions, batch size, condition number, and seed. They match the GPU case metadata but are not guaranteed to be the exact GPU input tensors. Float32 quantization can also move the realized condition number for `cond=1e8`.
