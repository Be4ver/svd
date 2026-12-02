#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
root="artifacts/block64-fusion-20261129"
baseline="../paco-blocked-jacobi-svd-baseline-refined/artifacts/allblocks-refinement-20261129/fixture-bin/original"
panel="../paco-blocked-jacobi-svd-static/artifacts/order-root-cause/baseline-last-active-analysis.panel.npy"
candidate="$root/fixture-bin/fused"

python3 tests/check_block64_short_exclusion.py --baseline "$baseline" --candidate "$candidate" \
  --input-dir "$root/fixture-short-active/input" --artifacts "$root/short-exclusion" --device 1 \
  > logs/block64-short-exclusion.log 2>&1

for name in inactive active tail-active last-inactive last-active; do
  case "$name" in
    inactive) extra=() ;;
    active) extra=(--correlation 1.3) ;;
    tail-active) extra=(--columns 7169 --correlation 1.3) ;;
    last-inactive) extra=(--pivot-row 63 --pivot-column 63) ;;
    last-active) extra=(--pivot-row 63 --pivot-column 63 --correlation 1.3) ;;
  esac
  python3 tests/check_native_baseline_fixture.py --original "$baseline" --refined "$candidate" \
    --panel "$panel" --artifacts "$root/fixture-$name" --device 1 --block 64 "${extra[@]}" \
    > "logs/block64-fixture-$name.log" 2>&1
done
