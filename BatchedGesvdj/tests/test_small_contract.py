from pathlib import Path
import re
import tempfile
import unittest

from host_compile import compile_and_run


ROOT = Path(__file__).resolve().parents[1]


class SmallPathContractTest(unittest.TestCase):
    def test_small_dispatch_and_order24_batch_tail_alignment(self):
        with tempfile.TemporaryDirectory() as tmp:
            compile_and_run(ROOT / 'tests' / 'small_contract_cli.cpp', tmp)

    def test_values_and_null_space(self):
        with tempfile.TemporaryDirectory() as tmp:
            compile_and_run(ROOT / 'tests' / 'values_only_test.cpp', tmp)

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

    def test_direct_kernel_uses_resident_panels(self):
        kernel = (ROOT / 'resident_kernel.cpp').read_text(encoding='utf-8')
        self.assertIn('KERNEL_TYPE_AIV_ONLY', kernel)
        self.assertIn('vec.RunResidentDirect(', kernel)
        vec = (ROOT / 'small_vector.hpp').read_text(encoding='utf-8')
        self.assertIn('InitializeMatrixGroup(ids, count)', vec)
        self.assertIn('FinalizeResidentTail(ids, count)', vec)

    def test_direct_resident_packs_rows_from_already_sorted_panel(self):
        vector = (ROOT / 'small_vector.hpp').read_text(encoding='utf-8')
        direct_start = vector.index('auto directScales = rotation_.ResidentScales()')
        direct_end = vector.index('inline float RightRowScale', direct_start)
        direct_init = vector[direct_start:direct_end]
        self.assertIn('Copy(matrixPanel[k * colsPad_], sortedPanel[k * matrixElems]', direct_init)
        self.assertIn('d_, {1, 1, dstStep, srcStep}', direct_init)
        # Simulate Copy's repeat strides in 32-byte blocks. Include every
        # partial panel, since its row pitch uses live count, not capacity.
        for order in (8, 16, 24, 32):
            for cols in (8, 16, 24, 32):
                for count in range(1, (16 if order <= 16 else 8) + 1):
                    pitch = count * cols // 8
                    self.assertLessEqual(pitch, 255)
                    size = order * cols
                    self.assertLessEqual(size * count, 8192)
                    self.assertEqual(size * count % 64, 0)
                    got = [None] * (order * count)
                    for k in range(count):
                        for row in range(order):
                            src = k * size + row * (cols // 8) * 8
                            dst = k * cols + row * pitch * 8
                            got[dst // cols] = src
                    self.assertEqual(got, [k * size + r * cols
                                           for r in range(order) for k in range(count)])

    def test_direct_resident_sweep_controls_are_plumbed_to_metrics(self):
        main = (ROOT / 'main.cpp').read_text(encoding='utf-8')
        kernel = (ROOT / 'resident_kernel.cpp').read_text(encoding='utf-8')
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
