"""The summary rejects changes in results, coverage or measurement protocol."""
import copy
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_balance import cases_from_csv, gpu_row, make_input, summarize
from export_profiles import describe
from profile_balance import core_count, lane_count
from profile_fast import mixed_kernel_count


class BalanceTests(unittest.TestCase):
    def setUp(self):
        a = dict(variant='baseline', ms=[500., 8., 12.], seed_ms=[500., 2., 2.],
                 finish_ms=[500., 5., 7.], sweeps=[1, 10], output_sha256={'sigma.bin':'x'},
                 stage1='static', stage3='static', binary_sha256='a')
        b = dict(a, variant='candidate', ms=[700., 5., 5.], stage3='balanced',
                 binary_sha256='b', finish_ms=[700., 3., 3.])
        self.record = dict(case='kappa1e4_16', m=16, n=16, mode='withU',
                           trials=[copy.deepcopy(r) for r in (a, b, b, a)])

    def test_hot_medians_and_modes(self):
        result = summarize(self.record)
        self.assertEqual(result['baseline_ms'], 10.)
        self.assertEqual(result['baseline_hot_samples'], 4)
        self.assertEqual(result['baseline_min_ms'], 8.)
        self.assertEqual(result['baseline_max_ms'], 12.)
        self.assertEqual(result['baseline_mad_ms'], 2.)
        self.assertEqual(result['speedup_total'], 2.)
        self.assertEqual(result['speedup_seed'], 1.)
        self.assertEqual(result['speedup_finish'], 2.)
        self.record['mode']='fp16'
        for t in self.record['trials']:
            t['seed_ms']=t['finish_ms']=[]
        self.assertIsNone(summarize(self.record)['speedup_finish'])

    def test_rejects_mismatch_and_partial_trials(self):
        for k, v in [('sweeps', [1,9]), ('output_sha256', {}), ('ms', [1.]),
                     ('stage3', 'static'), ('binary_sha256', 'c'), ('variant', 'baseline'),
                     ('ms', [3., -1., 5.]), ('finish_ms', [3., float('inf'), 5.])]:
            record=copy.deepcopy(self.record)
            record['trials'][1][k]=v
            with self.subTest(k=k, v=v), self.assertRaises(ValueError):
                summarize(record)

    def test_generate_and_reuse_read_only_input(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            case='kappa1e4_16'
            saved=root/case/'input'
            saved.mkdir(parents=True)
            self.assertEqual(make_input(case, saved, None, None), (saved, 16, 16))
            self.assertEqual((saved/'A_batch.bin').stat().st_size, 16*16*4)
            self.assertEqual(make_input(case, root, None, root), (saved, 16, 16))
            for bad in ('kappa1e4_0', 'kappa1e4_8193', '../test_16', 'gen4_64_32_2'):
                with self.assertRaises(ValueError):
                    make_input(bad, root, None, None)

    def test_mixed_profile_launch_order(self):
        for steps in range(1,9):
            for right_after in range(steps+1):
                expected = ['initial_qr','fp16_seed']
                for k in range(1,steps+1):
                    expected.append('basis_qr_'+str(k))
                    if k==right_after:
                        expected += ['refresh_right_qr','refresh_left_qr']
                expected.append('fp32_finish')
                count=mixed_kernel_count(steps,right_after!=0)
                self.assertEqual([describe('mixed',i,count,right_after) for i in range(count)],
                                 expected)

    def test_lane_counts(self):
        for jobs in (1, 8, 16, 20, 21, 32, 39, 40, 41, 64, 128, 256):
            for schedule in ('static', 'sweep', 'balanced'):
                totals = [0]*40
                for sweep in range(15):
                    counts = [lane_count(w, jobs, schedule, sweep) for w in range(40)]
                    self.assertEqual(sum(counts), jobs*(2*jobs-1))
                    totals = [x+y for x,y in zip(totals,counts)]
                    if schedule == 'sweep':
                        self.assertLessEqual(max(totals)-min(totals), 2*jobs-1)
                    if schedule == 'balanced':
                        self.assertLessEqual(max(counts)-min(counts), 1)
                        self.assertLessEqual(max(totals)-min(totals), 1)
                    for g in range(20):
                        self.assertEqual(sum(counts[2*g:2*g+2]), core_count(g,jobs,schedule,sweep))

    def test_csv_batch_filter_and_speedup_direction(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'gpu.csv'
            path.write_text('case_id,batch,m,n,dtype,cond_exp,cond,seed,time_withU_ms,\n'
                            '3,2,16,16,float32,4,10000,3,1,x\n'
                            '7,1,16,16,float32,4,10000,7,15,y\n')
            [(case,row)] = cases_from_csv(path)
            self.assertEqual(case,'gen4_16_16_7')
            self.assertEqual(cases_from_csv(path,[7]), [(case,row)])
            with self.assertRaises(ValueError):
                cases_from_csv(path,[3])
            merged = gpu_row(row,[summarize(self.record)])
            self.assertEqual(merged['speedup_mixed_withU'],3.)
            self.assertEqual(merged['speedup_mixed_vs_static_withU'],2.)
            self.assertEqual(merged[''],'y')
            self.assertNotIn('npu_mixed_withU_ms',row)


if __name__ == '__main__':
    unittest.main()
