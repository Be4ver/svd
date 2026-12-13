#!/usr/bin/env python3
"""Pair a chosen final FP32 block width with the regular benchmark and validator."""
import argparse
import sys

import benchmark_fast


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
        epilog='All additional arguments follow benchmark_fast.py. Provide --binary, '
               '--input-root, --generated, --out, --cases. Use a new directory for each width.')
    parser.add_argument('--final-block', choices=('16', '32', '64'), required=True)
    parser.add_argument('--modes', choices=('mixed', 'fp32'), nargs='+', default=['mixed','fp32'])
    opt, rest = parser.parse_known_args()
    # Keep QR and seed selection, rotation tolerance and all accuracy checks
    # identical to benchmark_fast. Its records contain the full solver argv.
    saved_flags = benchmark_fast.FLAGS.copy()
    original = sys.argv[1:]
    try:
        for mode, flag in [('fp32', '--block'), ('mixed', '--mp-fp32-block')]:
            binary, flags = saved_flags[mode]
            benchmark_fast.FLAGS[mode] = (binary, flags+' '+flag+' '+opt.final_block)
        sys.argv[1:] = [*rest, '--modes', *opt.modes]
        return benchmark_fast.main()
    finally:
        sys.argv[1:] = original
        benchmark_fast.FLAGS.update(saved_flags)


if __name__ == '__main__':
    raise SystemExit(main())
