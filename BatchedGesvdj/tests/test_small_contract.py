from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class SmallPathContractTest(unittest.TestCase):
    def test_small_dispatch_and_order24_batch_tail_alignment(self):
        compiler = shutil.which('g++') or shutil.which('clang++') or shutil.which('c++')
        if compiler is None:
            self.skipTest('host C++ compiler is unavailable')
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / 'small_contract'
            subprocess.run([
                compiler, '-std=c++17', '-Wall', '-Wextra', '-Werror',
                '-I', str(ROOT), str(ROOT / 'tests' / 'small_contract_cli.cpp'),
                '-o', str(exe),
            ], check=True)
            subprocess.run([str(exe)], check=True)

    def test_resident_rotations_use_fused_full_panel_updates(self):
        source = (ROOT / 'small_rotation.hpp').read_text(encoding='utf-8')
        interleaved_start = source.index('void RotateResidentRingShiftPanelsInterleaved(')
        interleaved_end = source.index('\n    __aicore__ inline void ', interleaved_start)
        interleaved = source[interleaved_start:interleaved_end]
        operations = (
            'Mul(dstV[pairFloats]', 'Mul(qDstV[pairFloats]',
            'MulAddDst(dstV[pairFloats]', 'MulAddDst(qDstV[pairFloats]',
        )
        positions = [interleaved.index(op) for op in operations]
        self.assertEqual(positions, sorted(positions))

        fused_start = source.index('void RotateResidentRingShiftPanel(')
        fused_end = source.index('\n    __aicore__ inline void ', fused_start)
        fused = source[fused_start:fused_end]
        self.assertLess(
            fused.index('dstU[lastPairOffset]'),
            fused.index('Muls(sine, sine, -1.0f'))

        methods = (
            'SolveResidentTailOrder32Single', 'SolveResidentTailOrder32',
            'SolveResidentTailOrder24', 'SolveResidentTailOrder16',
            'SolveResidentTailOrder8',
        )
        for name in methods:
            signature = f'__aicore__ inline void {name}('
            start = source.index(signature)
            next_method = source.find('\n    __aicore__ inline void ', start + len(signature))
            body = source[start: next_method if next_method >= 0 else len(source)]
            self.assertIn('RotateResidentRingShiftPanel', body, name)
            self.assertNotIn('Mul(rotTmp_', body, name)
        order32_start = source.index('__aicore__ inline void SolveResidentTailOrder32(')
        order24_start = source.index('__aicore__ inline void SolveResidentTailOrder24(', order32_start)
        order32 = source[order32_start:order24_start]
        self.assertNotIn(
            'CopyRotationBuffer(residentQ_, srcB, 2 * qPanelFloats)', order32)

    def test_zero_prelude_path_initializes_and_finalizes_in_resident_ub(self):
        vector = (ROOT / 'small_vector.hpp').read_text(encoding='utf-8')
        kernel = (ROOT / 'small_kernel.hpp').read_text(encoding='utf-8')
        self.assertIn('RunResidentDirect(', vector)
        self.assertRegex(vector, r'InitializeMatrixGroup\(ids,\s*\w+,\s*true\)')
        self.assertIn('SolveResidentTail(', vector)
        self.assertIn('ResidentScales()', vector)
        self.assertIn('SmallUseResidentDirect(gramOrder, batch, order32Route)', kernel)
        self.assertIn('SmallResidentDirectScaleStartFloats(',
            (ROOT / 'small_path_contract.hpp').read_text(encoding='utf-8'))

    def test_direct_resident_packs_rows_from_already_sorted_panel(self):
        vector = (ROOT / 'small_vector.hpp').read_text(encoding='utf-8')
        direct_start = vector.index('if (residentDirect) {')
        direct_end = vector.index('\n        rotation_.V2M3();', direct_start)
        direct_init = vector[direct_start:direct_end]
        self.assertIn('sortedPanel[k * matrixElems + row * colsPad_]', direct_init)
        self.assertNotIn('sortedPanel[k * matrixElems + srcRow * colsPad_]', direct_init)

    def test_direct_resident_sweep_controls_are_plumbed_to_metrics(self):
        main = (ROOT / 'main.cpp').read_text(encoding='utf-8')
        kernel = (ROOT / 'small_kernel.hpp').read_text(encoding='utf-8')
        vector = (ROOT / 'small_vector.hpp').read_text(encoding='utf-8')
        self.assertIn('--resident-row-reorder', main)
        self.assertIn('resident_row_reorder_sweep', main)
        self.assertIn('SortResidentRows(', vector)

    def test_throughput_path_defaults_to_no_resident_row_reorder(self):
        main = (ROOT / 'main.cpp').read_text(encoding='utf-8')
        self.assertTrue(re.search(
            r'const int residentRowReorderSweep = c\.residentRowReorderSweep < 0\s*'
            r'\? 0 : c\.residentRowReorderSweep;', main),
            'the throughput default must skip resident row reordering')

    def test_queue_resident_tail_applies_requested_bq_reorder(self):
        kernel = (ROOT / 'small_kernel.hpp').read_text(encoding='utf-8')
        vector = (ROOT / 'small_vector.hpp').read_text(encoding='utf-8')
        self.assertTrue(
            'vec.RunQueue(signals, queueDepth, activeCores, maxSweeps,\n'
            '        tol, fixed, residentRowReorderSweep);' in kernel,
            'RunAiv must forward the requested resident reorder sweep to its queue')
        queue_start = vector.index('void RunQueue(')
        queue_end = vector.index(
            '\n    __aicore__ inline void RunResidentChunkSweeps(', queue_start)
        queue = vector[queue_start:queue_end]
        self.assertIn('rowReorderSweep', queue)
        self.assertIn('SolveResidentQueueChunkWithReorder(', queue)
        helper_start = vector.index(
            'void SolveResidentQueueChunkWithReorder(')
        helper_end = vector.index('\n    __aicore__ inline void ', helper_start + 1)
        helper = vector[helper_start:helper_end]
        solves = [i for i in range(len(helper))
            if helper.startswith('rotation_.SolveResidentTail(', i)]
        row_sort = helper.index('rotation_.SortResidentRows(')
        self.assertEqual(len(solves), 3)
        self.assertLess(solves[1], row_sort)
        self.assertLess(row_sort, solves[2])
        self.assertNotIn(', true);', helper[:row_sort],
            'the first queue segment must load the GM-resident B/Q panels')
        self.assertIn(', true);', helper[row_sort:],
            'the post-sort segment must resume from the current UB B/Q panels')

    def test_resident_reorder_uses_at_most_two_full_solves(self):
        vector = (ROOT / 'small_vector.hpp').read_text(encoding='utf-8')
        start = vector.index('void RunResidentChunkSweeps(')
        end = vector.index('\nprivate:', start)
        body = vector[start:end]
        solve_calls = [i for i in range(len(body))
            if body.startswith('rotation_.SolveResidentTail(', i)]
        self.assertEqual(len(solve_calls), 2)
        sort_call = body.index('SortResidentRows(')
        self.assertLess(solve_calls[0], sort_call)
        self.assertLess(sort_call, solve_calls[1])

    def test_resident_row_sort_copies_rows_without_scalar_gather_indices(self):
        source = (ROOT / 'small_rotation.hpp').read_text(encoding='utf-8')
        start = source.index('void SortResidentRows(')
        end = source.index('\n    __aicore__ inline LocalTensor<float> InitializeSortedB', start)
        body = source[start:end]
        self.assertNotIn('gatherIndices', body)
        self.assertNotIn('Gather(', body)
        self.assertIn('Copy(trans_[output]', body)
        self.assertIn('Copy(qSorted[output]', body)

    def test_fused_resident_rotation_matches_cyclic_ring_mapping(self):
        for pair_count in (4, 8, 12, 16):
            u_rot = [f'u{i}' for i in range(pair_count)]
            v_rot = [f'v{i}' for i in range(pair_count)]

            # Three contiguous destinations: U[0], U[1..P-2], U[P-1].
            out_u = ([u_rot[0]] + u_rot[2:] + [v_rot[-1]])
            # Two contiguous destinations: V[0], V[1..P-1].
            out_v = ([u_rot[1]] + v_rot[:-1])
            self.assertEqual(len(out_u), pair_count)
            self.assertEqual(len(out_v), pair_count)
            self.assertEqual(out_u, [u_rot[0], *u_rot[2:], v_rot[-1]])
            self.assertEqual(out_v, [u_rot[1], *v_rot[:-1]])

        source = (ROOT / 'small_rotation.hpp').read_text(encoding='utf-8')
        methods = (
            'SolveResidentTailOrder32Single', 'SolveResidentTailOrder32',
            'SolveResidentTailOrder24', 'SolveResidentTailOrder16',
            'SolveResidentTailOrder8',
        )
        for name in methods:
            signature = f'__aicore__ inline void {name}('
            start = source.index(signature)
            next_method = source.find('\n    __aicore__ inline void ', start + len(signature))
            body = source[start: next_method if next_method >= 0 else len(source)]
            self.assertIn('RotateResidentRingShiftPanel(', body, name)
            self.assertNotIn('CyclicRingShift(', body, name)
            if name in ('SolveResidentTailOrder32', 'SolveResidentTailOrder24',
                        'SolveResidentTailOrder16'):
                self.assertIn('CopyRotationBuffer(g_, scratchB, d_ * rowFloats)', body, name)

    def test_resident_norm_cache_updates_without_round_scalar_sync(self):
        source = (ROOT / 'small_rotation.hpp').read_text(encoding='utf-8')
        self.assertIn('kResidentNormRefreshPeriod', source)
        methods = (
            'SolveResidentTailOrder32', 'SolveResidentTailOrder24',
            'SolveResidentTailOrder16', 'SolveResidentTailOrder8',
        )
        for name in methods:
            signature = f'__aicore__ inline void {name}('
            start = source.index(signature)
            next_method = source.find('\n    __aicore__ inline void ', start + len(signature))
            body = source[start: next_method if next_method >= 0 else len(source)]
            self.assertIn('UpdateResidentNormCache(', body, name)
            round_start = body.index('for (int32_t round = 0; round < d_ - 1; ++round)')
            round_end = body.index('\n            VectorToScalar();', round_start)
            round_body = body[round_start:round_end]
            self.assertNotIn('HardEvent::V_S', round_body, name)
            self.assertNotIn('HardEvent::S_V', round_body, name)
            if name == 'SolveResidentTailOrder16':
                self.assertIn('SmallResidentOrder16NormCacheStartFloats()', body)

    def test_compact_single_has_no_round_scalar_handoff(self):
        source = (ROOT / 'small_rotation.hpp').read_text(encoding='utf-8')
        start = source.index('void SolveResidentTailCompactSingle(')
        end = source.index('void SolveResidentTailOrder16Single(', start)
        method = source[start:end]
        round_start = method.index('for (int32_t round = 0; round < d_ - 1; ++round)')
        round_end = method.index('\n            VectorToScalar();', round_start)
        body = method[round_start:round_end]
        for operation in ('HardEvent::V_S', 'HardEvent::S_V', 'GetValue(', 'SetValue('):
            self.assertNotIn(operation, body)

    def test_order32_full_width_resident_reduction_contract(self):
        source = (ROOT / 'small_rotation.hpp').read_text(encoding='utf-8')
        helper_start = source.index(
            '__aicore__ inline void ReduceResidentOrder32Panel(')
        helper_end = source.index('\n    __aicore__ inline void ', helper_start + 1)
        helper = source[helper_start:helper_end]
        self.assertIn('BlockReduceSum(stage1, src, rows / 2, 64, 1, 1, 8)', helper)
        self.assertIn('PairReduceSum(stage2, stage1, rows / 16, 64, 1, 1, 8)', helper)
        self.assertIn('PairReduceSum(dst, stage2, rows / 32, 64, 1, 1, 8)', helper)

        method_start = source.index(
            '__aicore__ inline void SolveResidentTailOrder32(')
        method_end = source.index(
            '\n    __aicore__ inline void SolveResidentTailOrder24(', method_start)
        method = source[method_start:method_end]
        self.assertIn('if (colsPad == 32)', method)
        self.assertGreaterEqual(method.count('ReduceResidentOrder32Panel('), 3)

    def test_high_kappa_runner_accepts_row_reorder_ablations(self):
        source = (ROOT / 'tests' / 'validate_high_kappa.py').read_text(encoding='utf-8')
        self.assertIn('--resident-row-reorder', source)

if __name__ == '__main__':
    unittest.main()
