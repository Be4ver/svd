#!/usr/bin/env python3
"""Keep the deployed circle seed, switch only the FP32 matching after projection."""
import argparse
import gzip
import json
from pathlib import Path

from compact_trial import CompactSolver, experiments, ex


class FinishOnly(CompactSolver):
    def solve(self, matrix, b, anti, seed=False, vectors=False, cap=40):
        result = super().solve(matrix, b, anti, seed, vectors, cap)
        if not seed:
            result[0]['finish_source'] = ex.sha(Path(__file__))
        return result


def options():
    return {'finish_'+name: (False, 'circle', order, 0)
            for name, (_, seed, order, extra) in experiments().items()
            if seed == 'anti' and not extra}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('csv', 'generator', 'library', 'history', 'out'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--case-ids', nargs='+', required=True, type=int)
    p.add_argument('--variants', nargs='+', choices=options(),
                   default=['finish_anti', 'finish_p4d8', 'finish_p4d16'])
    p.add_argument('--workers', type=int, default=3)
    a = p.parse_args()
    if not 1 <= a.workers <= 20 or 'finish_anti' not in a.variants:
        p.error('select 1..20 CPU workers and include the finish_anti control')
    a.out.mkdir(exist_ok=True, parents=True)
    a.reference = True
    solver = FinishOnly(a.library, a.workers)
    with gzip.open(a.history, 'rt') as stream:
        prior = {int(r['source_row']['case_id']):r for r in map(json.loads, stream)}
    ex.VARIANTS.update(options())
    for tag, row in ex.cases_from_csv(a.csv, a.case_ids):
        ex.run_case(a, solver, tag, row, prior[int(row['case_id'])])
