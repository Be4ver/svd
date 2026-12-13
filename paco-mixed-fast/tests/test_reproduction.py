"""Offline tests for the generation audit and the single-variable block trial."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_fast
import benchmark_final_block
from replay_inputs import generate


class ReproductionTest(unittest.TestCase):
    def test_all_generator_families_replay(self):
        with tempfile.TemporaryDirectory() as temp:
            opts = SimpleNamespace(input_root=Path(temp), generated=Path(temp))
            for spectrum in ('kappa1e8', 'clustered', 'dct_k100', 'gaussian', 'haar1e4'):
                case = spectrum+'_32'
                folder, info = benchmark_fast.prepare(opts, case)
                matrix = generate(case, info['n'])
                saved = np.fromfile(folder/'A_batch.bin', np.float32).reshape(32, 32)
                np.testing.assert_array_equal(matrix, saved)
        with self.assertRaises(ValueError):
            generate('kappa1e4_32', 33)

    def test_final_block_selects_only_final_fp32_and_restores_options(self):
        original = benchmark_fast.FLAGS.copy()
        command = ['block', '--final-block', '32', '--cases', 'clustered_8192',
                   '--modes', 'mixed', 'fp32']
        initial = command.copy()

        def inspect():
            self.assertEqual(sys.argv, ['block', '--cases', 'clustered_8192',
                                        '--modes', 'mixed', 'fp32'])
            flags = benchmark_fast.FLAGS
            self.assertEqual(flags['mixed'][1], original['mixed'][1]+' --mp-fp32-block 32')
            self.assertEqual(flags['fp32'][1], original['fp32'][1]+' --block 32')
            self.assertEqual(flags['fp16'], original['fp16'])
            raise RuntimeError('test early exit')

        with patch.object(sys, 'argv', command), patch.object(benchmark_fast, 'main', inspect):
            with self.assertRaisesRegex(RuntimeError, 'test early exit'):
                benchmark_final_block.main()
            self.assertEqual(sys.argv, initial)
        self.assertEqual(benchmark_fast.FLAGS, original)


if __name__ == '__main__':
    unittest.main()
