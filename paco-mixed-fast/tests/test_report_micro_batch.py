"""Device log joins preserve the supplied table and never mix competing builds."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from report_micro_batch import merge


class BatchJoin(unittest.TestCase):
    def setUp(self):
        self.row = dict(case_id='1', m='8', n='8', batch='40', cond='100', seed='9',
                        suite='batch', dtype='float32', time_withU_ms='12', time_noU_ms='4')
        self.rows = [dict(self.row, npu_withU_ms='7'), dict(self.row, case_id='2')]
        modes = {}
        for mode in ('withU', 'noU'):
            vectors = mode == 'withU'
            times = [80., 2., 4.]
            events = [dict(total_stream_ms=t, stage3_converged=True, converged_matrices=40)
                      for t in times]
            meta = dict(stream_ms=times, runs=events, converged=True, precision='mixed',
                        rows=8, cols=8, batch=40, compute_u=vectors, compute_vt=vectors,
                        b_rows=0, device_resident=True)
            modes[mode] = dict(metrics=meta, median_ms=3., output_sha256={'sigma.bin': '1'*64})
        modes['withU']['accuracy'] = dict(s_mean=0., s_max=0., u_mean=0., u_max=0.,
            smin_rel_max=0., reconstruction_max=0., u_orth_max=0., vt_orth_max=0.)
        cfg = dict(edges=False, mid=False, worker='2'*64, warmups=1, hot=2)
        self.record = dict(source=self.row, modes=modes, identity=cfg, input_sha256='3'*64)

    def test_event_median_and_join(self):
        merged, _, count = merge(self.rows, [self.record])
        self.assertEqual(count, 1)
        self.assertEqual(merged[0]['mixed_withU_speedup'], 4)
        self.assertEqual(merged[0]['mixed_noU_speedup'], 4/3)
        self.assertEqual(merged[0]['npu_withU_ms'], '7')
        self.assertEqual(merged[1], self.rows[1])

    def aspect(self):
        row = dict(self.row, case_id='2', suite='matrixsize', batch='1', m='320', n='64')
        cfg = dict(worker='2'*64, generator='5'*64, hot=2, common_seed=None, reference='none',
                   variants={'aspect': ['--preset', 'aspect']}, modes=['withU', 'noU'])
        modes = {}
        for mode in cfg['modes']:
            vectors = mode == 'withU'
            events = [dict(total_stream_ms=t, stage1_sweeps=1, stage3_sweeps=2,
                           stage3_converged=True) for t in [50., 3., 5.]]
            meta = dict(runs=events, converged=True, precision='mixed', preset='aspect',
                        rows=320, cols=64, batch=1, compute_u=vectors, compute_vt=vectors,
                        qr_preprocess=True, qr_row_norm_order=False, accurate_tail=True,
                        tolerance=2.5 * 2**-23, b_rows=0, device_resident=True)
            hashes = {'sigma.bin': '1'*64}
            if vectors:
                hashes.update({k: '2'*64 for k in ['Q.bin', 'Vt.bin', 'Q_order.bin']})
            modes[mode] = dict(metrics=meta, device_ms=4., output_sha256=hashes,
                               accuracy={'probe_residual': 1e-7} if vectors else {})
        modes['noU']['sigma_mode_rel'] = 0
        rec = dict(source_row=row, variants=dict(aspect=modes), input_sha256='4'*64)
        return row, cfg, rec

    def test_join_aspect(self):
        row, cfg, rec = self.aspect()
        self.record['identity']['generator'] = cfg['generator']
        merged, _, count = merge([self.rows[0], row], [self.record], [(cfg, [rec])])
        self.assertEqual(count, 2)
        self.assertEqual(merged[1]['mixed_withU_speedup'], 3.)
        self.assertEqual(merged[1]['mixed_fp64_reference'], 0)
        self.assertNotIn('mixed_s_max', merged[1])
        self.assertEqual(merged[0]['mixed_fp64_reference'], 1)
        self.assertEqual(merged[0]['mixed_worker_sha256'], merged[1]['mixed_worker_sha256'])
        with self.assertRaises(ValueError):
            merge([row], [], [(dict(cfg, reference='all'), [rec])])
        rec['variants']['aspect']['withU']['accuracy'].update(
            s_mean=1e-8, s_max=1e-7, s_tail_error=1e-8, u_mean=1e-7, u_max=1e-6,
            reconstruction=1e-6, u_orth=1e-6, v_orth=1e-6)
        out, _, count = merge([row], [], [(dict(cfg, reference='all'), [rec])])
        self.assertEqual(out[0]['mixed_smin_rel_max'], 1e-8)
        self.assertEqual(count, 1)

    def test_batch_one_across_suites(self):
        row, cfg, rec = self.aspect()
        tiny, _, tiny_rec = self.aspect()
        tiny.update(case_id='3', suite='batch', m='8', n='8')
        for run in tiny_rec['variants']['aspect'].values():
            run['metrics'].update(rows=8, cols=8)
        self.record['identity']['generator'] = cfg['generator']
        joined, _, count = merge([tiny, self.rows[0], row], [self.record],
                                 [(cfg, [rec, tiny_rec])], batch_one=True, require_complete=True)
        self.assertEqual(count, 2)
        self.assertEqual([r['case_id'] for r in joined], ['3', row['case_id']])
        self.assertTrue(all(r['mixed_withU_ms'] == 4. for r in joined))
        with self.assertRaisesRegex(ValueError, 'unmeasured'):
            merge([row, tiny], [], [(cfg, [rec])], batch_one=True, require_complete=True)

    def test_complete_and_empty_filters(self):
        with self.assertRaisesRegex(ValueError, 'unmeasured'):
            merge(self.rows, [self.record], require_complete=True)
        with self.assertRaisesRegex(ValueError, 'no matching'):
            merge(self.rows, [self.record], batch_one=True)
        row, cfg, rec = self.aspect()
        with self.assertRaisesRegex(ValueError, 'same worker'):
            merge([self.row, row], [self.record], [(dict(cfg, worker='6'*64), [rec])],
                  batch_one=True)

    def test_reject_aspect_corruption(self):
        row, cfg, rec = self.aspect()
        self.record['identity']['generator'] = cfg['generator']
        for key, v in [('worker', '6'*64), ('generator', '7'*64), ('hot', 1),
                       ('common_seed', 9), ('variants', {'aspect': []})]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                merge([self.row, row], [self.record], [(dict(cfg, **{key: v}), [rec])])
        with self.assertRaises(ValueError):
            merge([row], [], [(cfg, [rec]), (cfg, [rec])])
        with self.assertRaises(ValueError):
            merge([row], [], [(cfg, [])])
        rec['variants']['aspect']['withU']['metrics']['compute_vt'] = False
        with self.assertRaises(ValueError):
            merge([row], [], [(cfg, [rec])])

    def test_reject_corruption(self):
        for key, value in (('seed', '1'), ('time_noU_ms', '3')):
            bad = dict(self.record, source=dict(self.row, **{key:value}))
            with self.assertRaises(ValueError):
                merge(self.rows, [bad])
        with self.assertRaises(ValueError):
            merge(self.rows, [self.record, self.record])
        with self.assertRaises(ValueError):
            merge(self.rows, [self.record, dict(self.record, source=self.rows[1],
                                               identity=dict(self.record['identity'], worker='4'*64))])
        self.record['modes']['noU']['metrics']['runs'][1]['stage3_converged'] = False
        with self.assertRaises(ValueError):
            merge(self.rows, [self.record])


if __name__ == '__main__':
    unittest.main()
