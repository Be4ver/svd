# 2026-12-25 follow-up profiling and wait-poll optimization

## Scope

This follow-up uses the local `cgesvdj` implementation and the real-valued
`paco-mixed-only` baseline. Standard LAPACK exposes `cgesvd` and `sgesvd`, while
this repository's `cgesvdj_main` and `paco-mixed-only` provide the NPU Jacobi
comparison used here.

All benchmark matrices are dense `complex64` inputs with nonzero real and
imaginary parts. The 8192 case uses the same condition-number-10000 input and
configuration as the delivery comparison.

## `msprof op` findings

The saved valid 8192 profiler capture is in
`../optimization-20261224/delivery-validation/profile-8192`. Mean overlapping
PipeUtilization values are

| Engine | Cube / Vector | Scalar | Main transfer metrics |
|---|---:|---:|---|
| AIC | Cube 36.45% | 32.17% | MTE1 20.90%, MTE2 13.27%, Fixpipe 17.97% |
| AIV | Vector 15.86% | 13.89% | MTE2 0.60%, MTE3 1.06% |

The 8192 trace reports roughly 0.79 s of AIV local pipeline work and about
2.94 s of explicit AIV waiting per endpoint. AIC Gram and Apply work remains the
producer-side limiter. The valid 512 capture is under `../current-lapack-test-20261225/profile-current-512`.

## Code change

`src/kernel.cpp` now uses `WaitEpoch` for asynchronous mailbox polling. It keeps
cache invalidation and DDR visibility, but performs them once per 32 volatile GM
loads instead of on every spin. `src/blocked_cube.hpp` uses the same helper for
the AIC row-version waits. The epoch publication protocol, participants and
phase barriers are unchanged.

An attempted 1024-wide Gram K tile was rejected because it caused
`aclrtSynchronizeStream` error `ACL 507015` on 8192 inputs. The source was
restored to the validated 512-wide tile.

## Results

| Case | Previous binary median | New binary median | New / previous | Notes |
|---|---:|---:|---:|---|
| 8192×8192, cond=10000 | 5002.372 ms | 4982.617 ms | 0.9961 | 3 samples, output vectors disabled |
| 512×512, cond=10000 | 42.862999 ms | 42.417599 ms | 0.9896 | 3 samples, output vectors enabled |

The 8192 change is a small improvement within shared-device run-to-run noise.
It does not change the previously established delivery result of 3.971× complex
to real time ratio. The 512 blocked numerical check passed with residual
`1.40e-6`, spectrum error `1.61e-7`, U orthogonality `1.48e-5`, and Vᴴ
orthogonality `4.12e-6`.

The full 8192 metrics and 512 numerical check are stored beside this README.

