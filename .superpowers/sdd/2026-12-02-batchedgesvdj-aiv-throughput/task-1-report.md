# Task 1 report

## RED

Command, run from `BatchedGesvdj`:

```text
python tests/test_small_contract.py
```

Output before production helper edits:

```text
FAIL: test_small_dispatch_and_queue_tail_contract
AssertionError: 3221226505 != 0 : Assertion failed: groupWidth == (order == 8 ? 32 : order == 16 ? 16 : 8), file ...\tests\small_contract_cli.cpp, line 46
Ran 1 test ...
FAILED (failures=1)
```

The old implementation returned repeat width 4 for Gram order 32 while the new contract expected 8.

## GREEN

Command, run from `BatchedGesvdj` after adding the constexpr helpers:

```text
python tests/test_small_contract.py
```

Output:

```text
.
----------------------------------------------------------------------
Ran 1 test in 0.335s

OK
```

`git diff --check` also passed.

## Commit

Implementation commit: `442935f8d24395facc581c89d50b8f2ae5628b76` (`test: define batched Jacobi scheduling contracts`).

## Self-review

- Added a separate full-repeat-width helper, leaving the existing device repeat-group helper and current kernel behavior unchanged for Task 1.
- Coefficient-plane sizing yields 4096 floats for order 32, and two planes total 8192 floats. Compact scratch sizing yields 512 floats for order 32.
- The cyclic schedule test checks every round's disjoint rows, complete unordered-pair coverage exactly once, and rejection of unsupported orders and invalid indices. The scheduling helper accepts only Gram order, round, and pair index, so partial resident counts do not affect the map.
- Only the host contract header and requested host test files changed. No device kernel code was modified.
- Hardware/CANN compilation was outside this host-contract task and was not run.
