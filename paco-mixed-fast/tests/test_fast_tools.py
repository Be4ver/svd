"""Offline invariants for comparable device timings and accurate tail validation."""
import contextlib
import csv
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_fast import recognized_exit
from summarize_fast import merge
from validate_mixed import verify


class TestComparison(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)

    def record(self, name, mode, times, status='passed', binary=None, fingerprint='input'):
        d = self.root/name
        f = d/'kappa1e8_4'/mode
        f.mkdir(parents=True)
        r = dict(case='kappa1e8_4', n=4, mode=mode, kappa=1e8,
                 cmd=['binary', '1', '4', '4', '1', '40', '100','--compute-u',
                      '--repeat','4','--tol','2.98023223876953125e-7'],
                 binary_sha256=binary or mode, input_sha256=fingerprint, ref_sha256='ref',
                 status=status, stream_ms=times, warm_ms=sum(times[1:])/(len(times)-1)
                 if len(times)>1 else None, converged=status=='passed',
                 max_relative_s=0., rel_s=0., recon=0., orth_u=0., orth_v=0., qa_b_rot=0.)
        (d/'results.json').write_text(json.dumps([r]))
        (f/'metrics.json').write_text(json.dumps(dict(stream_ms=times)))
        return d

    def result(self, *roots):
        dest = self.root/'output'
        with contextlib.redirect_stdout(io.StringIO()):
            merge(roots, dest)
        with (dest/'speedups.csv').open() as fp:
            return list(csv.DictReader(fp))

    def test_speedup_uses_warm_only(self):
        result = self.result(self.record('a','original',[1,9,10,11]),
                             self.record('b','mixed',[333,4,5,6]))
        self.assertEqual(len(result),1)
        self.assertEqual(float(result[0]['speedup']),2.)

    def test_reject_different_tolerances(self):
        a=self.record('a','original',[1,4,4,4])
        b=self.record('b','mixed',[1,2,2,2])
        data=json.loads((b/'results.json').read_text())
        data[0]['cmd'][-1]='1e-5'
        (b/'results.json').write_text(json.dumps(data))
        self.assertRaisesRegex(ValueError,'different tolerances',self.result,a,b)

    def test_exclude_failed_solver(self):
        result = self.result(self.record('a','vlow',[70],'not_converged'),
                             self.record('b','mixed',[7,4,5,6]))
        self.assertEqual(result[0]['speedup'],'')

    def test_reject_unmatched_input_or_binary(self):
        a = self.record('a','original',[1,2,2,2])
        b = self.record('b','mixed',[1,2,2,2],fingerprint='other')
        self.assertRaisesRegex(ValueError,'input or reference',self.result,a,b)
        c = self.record('c','fp32',[1,2,2,2],binary='build1')
        d = self.record('d','mixed',[1,2,2,2],binary='build2')
        self.assertRaisesRegex(ValueError,'different executables',self.result,c,d)

    def test_recognizes_only_explicit_legacy_nonconvergence(self):
        (self.root/'metrics.json').write_text(json.dumps(
            dict(converged=False,runs=[dict(stage3_converged=False)])))
        (self.root/'run.log').write_text('error: invalid completion')
        self.assertFalse(recognized_exit('vlow',1,self.root))
        (self.root/'run.log').write_text('error: FP32 V_low refinement did not converge')
        self.assertTrue(recognized_exit('vlow',1,self.root))
        self.assertFalse(recognized_exit('fp32',1,self.root))
        self.assertFalse(recognized_exit('qns',1,self.root))

    def test_tiny_singular_value_loss_is_visible(self):
        a = np.diag([1.,1e-8]).astype('f4')
        ref = np.diag(a).astype(float)
        np.array([1.,5e-9],'f4').tofile(self.root/'sigma.bin')
        np.eye(2,dtype='f4').tofile(self.root/'Vt.bin')
        errors = verify(a,self.root,ref)
        self.assertLess(errors['rel_s'],1e-7)
        self.assertAlmostEqual(errors['max_relative_s'],0.5,places=6)


if __name__ == '__main__':
    unittest.main()
