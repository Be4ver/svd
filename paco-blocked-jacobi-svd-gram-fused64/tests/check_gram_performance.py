#!/usr/bin/env python3
"""Check same-input repeated kernel-event improvement and numerical stability."""
import argparse
import json
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--results', type=Path, required=True)
p.add_argument('--sizes', type=int, nargs='+', default=[512, 1024, 4096])
a = p.parse_args()
d = json.loads(a.results.read_text())
for size in a.sizes:
    c = next(c for c in d['cases'] if c['size'] == size)
    for q in ['q_off', 'q_on']:
        s = c['summary'][q]
        assert s['repeat_outputs_identical'] and s['q_toggle_b_sigma_vt_identical']
        assert s['candidate']['samples'] >= 4
        assert s['candidate']['max_ms'] < s['baseline']['min_ms'], (size, q, 'timing ranges overlap or regression', s)
        assert s['candidate_time_reduction_percent'] > 0, (size, q, s)
        print(size, q, s['candidate_time_reduction_percent'])
