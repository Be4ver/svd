# Task 6 report

## Implementation

The host now builds eight `[8,32]` uint32 byte-offset templates, one for each resident tail count 1 through 8, and uploads the 8,192-byte table before ACL event creation and recording. The metrics include H2D byte count and the table layout. The kernel passes an immutable GM address through the launch chain; only AIV code consumes it. At the start of each order-32 resident chunk, AIV copies the selected 256-entry, 1,024-byte template into `broadcast_[256..512)` through the existing MTE3→MTE2→MTE2_V event sequence. This range is disjoint from coefficients at `broadcast_[0..136)` and `tmp_`/`tmp2_` rotation scratch. Each cyclic round now keeps only pair row-base vector additions and omits the former 256 scalar lane/column SetValue loop.

## RED / GREEN

- RED: `python -m unittest BatchedGesvdj.tests.test_small_contract` failed to compile because `SmallResidentGatherLaneOffsetBytes` did not exist.
- GREEN: `python -m unittest discover -s BatchedGesvdj/tests -p 'test_*.py'` passed (`Ran 1 test`, `OK`).
- `python -m py_compile BatchedGesvdj/tests/npu_edge_cases.py` completed with exit code 0.
- `git diff --check` passed.

## CANN and same-input comparison

The parent session built the candidate with CANN 8.2.RC1. Same-input Task 4 versus template timings used Q, sorting, default tolerance, 5 total event runs, and four post-warmup samples. Every pair used identical input SHA-256, matched sweep counts, and passed FP64 validation.

| Batch | Task 4 ms | Template ms | Relative change |
|---:|---:|---:|---:|
| 1 | 1.4733 | 1.3614 | 7.6% faster |
| 7 | 1.7598 | 1.6243 | 7.7% faster |
| 8 | 1.7703 | 1.6245 | 8.2% faster |
| 9 | 1.4866 | 1.3654 | 8.2% faster |
| 17 | 1.7765 | 1.6288 | 8.3% faster |
| 321 mixed | 4.7663 | 4.5830 | 3.8% faster |

Raw samples, matching input hashes, and FP64 error metrics are in `BatchedGesvdj/artifacts/resident-gather-templates-20261202/task4-template-boundary-comparison.json`, `task4-template-b1-b7-b321.json`, and `task4-template-b8-b9-b17.json`. Source and executable provenance is in `comparison-provenance.json`.

The full candidate edge suite passed. Timings were 0.984 ms for 8x8 batch 1281, 0.821 ms for 5x7 batch 1281, 1.840 ms for 11x15 batch 641, 0.705 ms for 16x16 batch 81, 4.578 ms for mixed 32x32 batch 321, and 4.522 ms for unsorted 19x31 batch 321. Per-case worker counts matched batch and all FP64 outputs validated. Detailed results are in `npu-edge-results.json`.

The no-Q batch-7 case completed and validated all 7 matrices in 9 sweeps, converged, and passed independent sigma/B/Vt FP64 checks with maximum error 1.33e-6. Its median was 1.20724 ms over four post-warmup values. The max-sweeps=6 batch-8 case completed all 8 matrices in six sweeps and reported `converged=false`. It was intentionally stopped at the sweep cap before FP64 validation. Raw completion counts and event samples are in `no-q-max-sweeps-results.json`.

The 8-KiB host-to-device upload happens before ACL event creation and event recording, so event timings exclude host upload. Each participating order-32 resident chunk incurs one 1-KiB GM-to-UB copy, which is included in kernel event timing. The matching input, Task 4 executable, and template executable hashes are recorded in provenance. The template candidate improved all six batch comparisons and passed the required output checks, so Task 6 is retained.


## Literal table contract follow-up

Added independent byte-offset literals for resident counts 1, 7, and 8, covering first/last columns and padded lanes, plus invalid resident-count, lane, and column inputs. `python -m unittest BatchedGesvdj.tests.test_small_contract` passed (`Ran 1 test`, `OK`), and `git diff --check` passed. No NPU rerun was needed.
