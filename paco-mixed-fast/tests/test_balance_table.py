"""Regression tests for the resident-worker table and its independent verification."""
import copy
import csv
import gzip
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from balance_table import export, orders, read_records, repeats, table, validate
from benchmark_balance_full import residual
from summarize_balance import summary


class TableTests(unittest.TestCase):
    def setUp(self):
        self.digest = '8'*64
        self.row = dict(case_id='373', m='4096', n='3136', dtype='float32', seed='373',
                        cond_exp='8', cond='100000000', time_withU_ms='7000',
                        time_noU_ms='6300', batch='1')
        sample = dict(source_row=self.row, input_sha256=self.digest, tolerance=2.98e-7,
                      seed_block=64, finish_block=32, probe_residual=1e-6, case='gen8_4096_3136_373')
        self.prev = dict(job=[373,4096,3136,8,373], input_sha256=self.digest, sigma_equal=True)
        for mode, pair in orders(373).items():
            sample[mode] = []
            self.prev[mode] = dict(sigma_hash=self.digest, converged=True, sweeps=[8]*4,
                                   tol=2.98e-7, stream_ms=[1111, 250, 220, 230], ms=230)
            for sched in pair:
                use = sched == 'auto'
                files = ['sigma.bin'] if mode=='noU' else ['sigma.bin','Vt.bin','Q.bin','Q_order.bin']
                sample[mode].append(dict(variant='candidate' if use else 'baseline',
                                         binary_sha256=self.digest, sweeps=[1, 8],
                                         output_sha256={name:self.digest for name in files},
                                         stage1='balanced' if use else 'static',
                                         stage3='balanced' if use else 'static',
                                         seed_ms=[11]*4, finish_ms=[95]*4,
                                         ms=[999,198,205,200] if use else [1111,210,220,243]))
        self.sample = sample

    def test_repeats_and_order(self):
        self.assertEqual(repeats(4096,1024), 4)
        self.assertEqual(repeats(4095,1024), 6)
        for k in range(16):
            pair = orders(k)
            self.assertEqual(set(pair['withU']), {'static','auto'})
            self.assertEqual(pair['noU'], pair['withU'][::-1])
        self.assertEqual(len({orders(k)['noU'] for k in range(16)}),2)

    def test_output_and_two_references(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            previous=root/'previous.jsonl.gz'
            previous.write_bytes(gzip.compress(json.dumps(self.prev).encode()))
            (root/'cases').mkdir()
            (root/'cases/373.json').write_text(json.dumps(self.sample))
            (root/'manifest.json').write_text(json.dumps(dict(worker=self.digest)))
            export(root,[(self.sample['case'],self.row)],previous)
            self.assertEqual(list(read_records(root/'trials.jsonl.gz')), [self.sample])
            with (root/'gpu_vs_npu.csv').open(newline='') as f:
                row, = csv.DictReader(f)
            self.assertEqual({k:row[k] for k in self.row},self.row)
            self.assertEqual(float(row['npu_mixed_noU_ms']),200)
            self.assertEqual(float(row['speedup_mixed_withU']),35)
            self.assertEqual(float(row['speedup_mixed_vs_static_noU']),1.1)
            self.assertEqual(float(row['speedup_mixed_vs_previous_noU']),1.15)
            groups = list(summary(root))
            self.assertEqual({r['group'] for r in groups},
                             {'overall','columns','cond_exp','shape','finish','first'})
            self.assertEqual({r['value'] for r in groups if r['group']=='first'}, {'static','auto'})
            for group in groups:
                self.assertEqual(group['speedup_from_sums'],1.1)
                self.assertEqual(group['previous_speedup_from_sums'],1.15)
                self.assertEqual(group['max_probe_id'],373)
                self.assertEqual(group['sum_auto_finish_ms'],95)
                self.assertEqual(group['median_gpu_speedup'],35 if group['mode']=='withU' else 31.5)
            export(root,[(self.sample['case'],self.row)])
            self.assertTrue(all(r['median_previous_speedup'] is None for r in summary(root)))
            self.prev['withU']['sigma_hash'] = 'a'*64
            previous.write_bytes(gzip.compress(json.dumps(self.prev).encode()))
            with self.assertRaises(ValueError):
                list(table([self.sample], self.digest, previous))

    def test_rejects_incomplete_or_changed_work(self):
        for key, value in [('finish_block',64),('case','bad'), ('probe_residual',float('nan')),
                           ('withU',[]),('input_sha256','bad')]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate(dict(self.sample, **{key:value}), self.digest)
        for key, val in [('variant','wrong'),('ms',[7,1]),('binary_sha256','bad'),
                         ('sweeps',[1,7]),('output_sha256',{'sigma.bin':'a'*64})]:
            sample=copy.deepcopy(self.sample)
            sample['withU'][0][key]=val
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate(sample,self.digest)
        sample=copy.deepcopy(self.sample)
        for t in sample['noU']:
            t['output_sha256']['sigma.bin']='2'*64
        with self.assertRaises(ValueError):
            validate(sample,self.digest)
        with self.assertRaises(ValueError):
            list(table([self.sample,self.sample],self.digest))

    def test_tall_probe(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            m,n = 7,4
            u=np.eye(m,n,dtype=np.float32)
            s=np.array([1,0.5,0.125,0.0625],dtype=np.float32)
            vt=np.eye(n,dtype=np.float32)[::-1]
            ((u*s)@vt).tofile(root/'A_batch.bin')
            s.tofile(root/'sigma.bin')
            u.tofile(root/'Q.bin')
            vt.tofile(root/'Vt.bin')
            self.assertLess(residual(root,root,m,n,377),1e-15)
            (2*s).tofile(root/'sigma.bin')
            self.assertAlmostEqual(residual(root,root,m,n,377),1.)


if __name__=='__main__':
    unittest.main()
