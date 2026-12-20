"""Host checks on factor layouts and SVD accuracy gates. No device access."""
import tempfile
import unittest
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from benchmark_same_npu import variants, inspect
from check_standalone_outputs import compare_outputs, factors


class Controls(unittest.TestCase):
    def test_fp16_normalization_and_output_consistency(self):
        def result(token,value,gain=False,sweeps=4):
            return {'sigma.bin':token},np.array([[value]],'f8'),gain,sweeps
        cases={'noU':result('a',1.),'Vt':result('b',1.001,True)}
        compare_outputs(cases)
        for trial in (result('c',1.003),result('b',1.03,True),result('a',1.,False,5)):
            with self.assertRaises(ValueError):
                compare_outputs({'noU':cases['noU'],'Vt':trial})
        with self.assertRaises(ValueError):
            compare_outputs({**cases,'withU':result('d',1.001,True)})

    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        values=np.array([4.,2.,1.],np.float32)
        self.ref=(np.diag(values).astype('f8'),np.eye(3),values.astype('f8'),np.eye(3))
        values.tofile(self.root/'sigma.bin')
        self.plan=variants(3,3)
        self.meta=dict(rows=3,cols=3,batch=1,precision='fp32',compute_u=False,compute_vt=False,
                       b_rows=0,qr_preprocess=False,qr_row_norm_order=False,fixed_sweeps=False,
                       preserve_small_vt=True,tolerance=2.5*2**-23,stream_ms=[30.,*range(1,11)],
                       block=16,stage3_pair_schedule='sweep',converged=True)

    def check(self,name='plain_off',code=0):
        self.meta['runs']=[dict(stage3_sweeps=100 if code else 3,stage3_converged=not code,
                                total_stream_ms=t) for t in self.meta['stream_ms']]
        (self.root/'metrics.json').write_text(json.dumps(self.meta))
        return inspect(self.root,self.plan[name],self.meta['compute_u'],self.ref,code)

    def test_restore_legacy_left_and_no_rotated_output(self):
        self.meta.update(compute_u=True,compute_vt=True)
        np.eye(3,dtype='f4')[[1,2,0]].tofile(self.root/'Q.bin')
        np.eye(3,dtype='f4').tofile(self.root/'Vt.bin')
        np.array([2,0,1],np.int32).tofile(self.root/'Q_order.bin')
        data=self.check()
        self.assertTrue(data['passes'])
        self.assertEqual(data['accuracy']['u_max'],0)
        self.assertEqual(data['median_ms'],5.5)
        np.array([2,0,0],np.int32).tofile(self.root/'Q_order.bin')
        with self.assertRaisesRegex(ValueError,'permutation'):
            self.check()
        (self.root/'B_rot.bin').touch()
        with self.assertRaisesRegex(ValueError,'output set'):
            self.check()

    def test_batched_tall_left_order(self):
        v=np.eye(4,dtype='f4')
        np.stack([v,v[::-1]]).tofile(self.root/'Q.bin')
        np.array([[3,1],[0,2]],np.int32).tofile(self.root/'Q_order.bin')
        np.array([[3.,1.],[5.,1.]],np.float32).tofile(self.root/'sigma.bin')
        (_,u,vt),_=factors(self.root,4,2,2,True,False,False)
        np.testing.assert_equal(u[1],u[0])
        self.assertIsNone(vt)

    def test_inaccurate_retained_but_distinguished(self):
        self.assertTrue(self.check()['passes'])
        np.array([4.,2.,.91],np.float32).tofile(self.root/'sigma.bin')
        self.assertFalse(self.check()['passes'])
        self.meta.update(converged=False)
        self.assertNotIn('median_ms',self.check(code=2))

    def test_matching_thin_contract(self):
        self.assertEqual(set(variants(1088,64)),{'iterated','mixed','aspect'})
        self.meta.update(precision='mixed',qr_preprocess=True,accurate_tail=True,
                         q_layout='thin_u',preset='aspect')
        self.assertTrue(self.check('aspect')['passes'])
        self.meta['compute_vt']=True
        with self.assertRaisesRegex(ValueError,'inconsistent'):
            self.check('aspect')

    def test_reject_iteration_and_sample_changes(self):
        self.meta.update(stream_ms=[20.,3.,4.])
        with self.assertRaisesRegex(ValueError,'samples'):
            self.check()
        self.meta['tolerance']=1.e-6
        with self.assertRaisesRegex(ValueError,'inconsistent'):
            self.check()


if __name__=='__main__':
    unittest.main()
