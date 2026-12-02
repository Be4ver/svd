# results.csv: all status=OK, tol=default gesvdjBatched cases

35 selected GPU cases. NPU timings use device 1, 3 warmups and 10 event samples; GPU/NPU times are in ms. Speedup = GPU min_ms / NPU min_ms. `comparison_valid` is false when the NPU did not converge. `comparison_raw.csv` preserves case ids, input hashes, statuses and raw timings. Since results.csv has no original GPU tensors, NPU inputs are deterministic synthetic matrices; details are in `run-manifest.json`.

| Case | Shape | Batch | Sort | Kappa | GPU ms | NPU ms | GPU/NPU | NPU converged | Valid |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| t1-f32-8x8-b4096-k1000000-s20261127-gesvdjBatched-econ-sort1-toldefault-sw100 | 8x8 | 4096 | 1 | 1000000.0 | 2.939 | 2.849 | 1.031 | True | True |
| t5-f32-8x8-b1-k100000000-s20261127-gesvdjBatched-econ-sort0-toldefault-sw100 | 8x8 | 1 | 0 | 100000000.0 | 0.181 | 0.170 | 1.065 | True | True |
| t5-f32-8x8-b1-k100000000-s20261127-gesvdjBatched-econ-sort1-toldefault-sw100 | 8x8 | 1 | 1 | 100000000.0 | 0.181 | 0.171 | 1.061 | True | True |
| t5-f32-16x16-b1-k100000000-s20261127-gesvdjBatched-econ-sort0-toldefault-sw100 | 16x16 | 1 | 0 | 100000000.0 | 0.215 | 0.992 | 0.217 | True | True |
| t5-f32-16x16-b1-k100000000-s20261127-gesvdjBatched-econ-sort1-toldefault-sw100 | 16x16 | 1 | 1 | 100000000.0 | 0.220 | 1.010 | 0.218 | True | True |
| t5-f32-24x24-b1-k100000000-s20261127-gesvdjBatched-econ-sort0-toldefault-sw100 | 24x24 | 1 | 0 | 100000000.0 | 0.339 | 4.392 | 0.077 | True | True |
| t5-f32-24x24-b1-k100000000-s20261127-gesvdjBatched-econ-sort1-toldefault-sw100 | 24x24 | 1 | 1 | 100000000.0 | 0.348 | 4.393 | 0.079 | True | True |
| t5-f32-32x32-b1-k100000000-s20261127-gesvdjBatched-econ-sort0-toldefault-sw100 | 32x32 | 1 | 0 | 100000000.0 | 0.342 | 5.732 | 0.060 | True | True |
| t5-f32-32x32-b1-k100000000-s20261127-gesvdjBatched-econ-sort1-toldefault-sw100 | 32x32 | 1 | 1 | 100000000.0 | 0.354 | 5.767 | 0.061 | True | True |
| t5-f32-8x8-b16-k100000000-s20261127-gesvdjBatched-econ-sort0-toldefault-sw100 | 8x8 | 16 | 0 | 100000000.0 | 0.194 | 0.255 | 0.760 | True | True |
| t5-f32-8x8-b16-k100000000-s20261127-gesvdjBatched-econ-sort1-toldefault-sw100 | 8x8 | 16 | 1 | 100000000.0 | 0.223 | 0.254 | 0.879 | True | True |
| t5-f32-16x16-b16-k100000000-s20261127-gesvdjBatched-econ-sort0-toldefault-sw100 | 16x16 | 16 | 0 | 100000000.0 | 0.271 | 1.108 | 0.245 | True | True |
| t5-f32-16x16-b16-k100000000-s20261127-gesvdjBatched-econ-sort1-toldefault-sw100 | 16x16 | 16 | 1 | 100000000.0 | 0.276 | 1.107 | 0.250 | True | True |
| t5-f32-24x24-b16-k100000000-s20261127-gesvdjBatched-econ-sort0-toldefault-sw100 | 24x24 | 16 | 0 | 100000000.0 | 0.369 | 4.849 | 0.076 | True | True |
| t5-f32-24x24-b16-k100000000-s20261127-gesvdjBatched-econ-sort1-toldefault-sw100 | 24x24 | 16 | 1 | 100000000.0 | 0.377 | 4.850 | 0.078 | True | True |
| t5-f32-32x32-b16-k100000000-s20261127-gesvdjBatched-econ-sort0-toldefault-sw100 | 32x32 | 16 | 0 | 100000000.0 | 0.441 | 6.216 | 0.071 | True | True |
| t5-f32-32x32-b16-k100000000-s20261127-gesvdjBatched-econ-sort1-toldefault-sw100 | 32x32 | 16 | 1 | 100000000.0 | 0.456 | 6.210 | 0.073 | True | True |
| t5-f32-8x8-b256-k100000000-s20261127-gesvdjBatched-econ-sort0-toldefault-sw100 | 8x8 | 256 | 0 | 100000000.0 | 0.306 | 0.352 | 0.870 | True | True |
| t5-f32-8x8-b256-k100000000-s20261127-gesvdjBatched-econ-sort1-toldefault-sw100 | 8x8 | 256 | 1 | 100000000.0 | 0.307 | 0.353 | 0.870 | True | True |
| t5-f32-16x16-b256-k100000000-s20261127-gesvdjBatched-econ-sort0-toldefault-sw100 | 16x16 | 256 | 0 | 100000000.0 | 0.539 | 1.625 | 0.332 | True | True |
| t5-f32-16x16-b256-k100000000-s20261127-gesvdjBatched-econ-sort1-toldefault-sw100 | 16x16 | 256 | 1 | 100000000.0 | 0.550 | 1.617 | 0.340 | True | True |
| t5-f32-24x24-b256-k100000000-s20261127-gesvdjBatched-econ-sort0-toldefault-sw100 | 24x24 | 256 | 0 | 100000000.0 | 0.696 | 7.927 | 0.088 | True | True |
| t5-f32-24x24-b256-k100000000-s20261127-gesvdjBatched-econ-sort1-toldefault-sw100 | 24x24 | 256 | 1 | 100000000.0 | 0.711 | 7.912 | 0.090 | True | True |
| t5-f32-8x8-b1024-k100000000-s20261127-gesvdjBatched-econ-sort0-toldefault-sw100 | 8x8 | 1024 | 0 | 100000000.0 | 0.775 | 0.814 | 0.952 | True | True |
| t5-f32-8x8-b1024-k100000000-s20261127-gesvdjBatched-econ-sort1-toldefault-sw100 | 8x8 | 1024 | 1 | 100000000.0 | 0.784 | 0.805 | 0.974 | True | True |
| t5-f32-16x16-b1024-k100000000-s20261127-gesvdjBatched-econ-sort0-toldefault-sw100 | 16x16 | 1024 | 0 | 100000000.0 | 1.416 | 4.444 | 0.319 | True | True |
| t5-f32-16x16-b1024-k100000000-s20261127-gesvdjBatched-econ-sort1-toldefault-sw100 | 16x16 | 1024 | 1 | 100000000.0 | 1.442 | 4.465 | 0.323 | True | True |
| t5-f32-8x8-b4096-k100000000-s20261127-gesvdjBatched-econ-sort0-toldefault-sw100 | 8x8 | 4096 | 0 | 100000000.0 | 2.855 | 2.909 | 0.981 | True | True |
| t5-f32-8x8-b4096-k100000000-s20261127-gesvdjBatched-econ-sort1-toldefault-sw100 | 8x8 | 4096 | 1 | 100000000.0 | 2.887 | 2.917 | 0.989 | True | True |
| t5-f32-16x16-b4096-k100000000-s20261127-gesvdjBatched-econ-sort0-toldefault-sw100 | 16x16 | 4096 | 0 | 100000000.0 | 5.248 | 14.937 | 0.351 | True | True |
| t5-f32-16x16-b4096-k100000000-s20261127-gesvdjBatched-econ-sort1-toldefault-sw100 | 16x16 | 4096 | 1 | 100000000.0 | 5.330 | 14.935 | 0.357 | True | True |
| t5-f32-8x8-b16384-k100000000-s20261127-gesvdjBatched-econ-sort0-toldefault-sw100 | 8x8 | 16384 | 0 | 100000000.0 | 11.152 | 10.842 | 1.029 | True | True |
| t5-f32-8x8-b16384-k100000000-s20261127-gesvdjBatched-econ-sort1-toldefault-sw100 | 8x8 | 16384 | 1 | 100000000.0 | 11.286 | 10.844 | 1.041 | True | True |
| t5-f32-8x8-b65536-k100000000-s20261127-gesvdjBatched-econ-sort0-toldefault-sw100 | 8x8 | 65536 | 0 | 100000000.0 | 44.364 | 44.161 | 1.005 | False | False |
| t5-f32-8x8-b65536-k100000000-s20261127-gesvdjBatched-econ-sort1-toldefault-sw100 | 8x8 | 65536 | 1 | 100000000.0 | 44.898 | 44.164 | 1.017 | False | False |

Summary: 33/35 cases are accuracy-qualified on both devices. NPU is faster in 5 valid cases, all among 8x8 workloads; it does not exceed GPU on 16x16, 24x24 or 32x32 in this selected set. The two invalid cases are 8x8, batch=65536, where NPU did not converge within the 100-sweep cap.

Detailed machine-readable data: [`comparison_raw.csv`](comparison_raw.csv) and [`run-manifest.json`](run-manifest.json).
