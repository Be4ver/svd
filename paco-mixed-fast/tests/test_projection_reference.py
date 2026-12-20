"""Host checks of projection signs, storage layout and cancellation."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reference_projection import expand, inputs, project


class TestSignedProjection(unittest.TestCase):
    def test_radix_ties_and_reconstruction(self):
        x = np.array([[-2.,-1.,-1/64,0.,1/64,1.,2.]],dtype='f4')
        planes = expand(x)
        self.assertEqual(planes.dtype, np.int8)
        self.assertLessEqual(int(np.abs(planes).max()),64)
        weights = np.array([2.0**(-5-7*i) for i in range(7)])
        np.testing.assert_array_equal(np.tensordot(weights,planes,1),x)

    def test_compact_and_tall_right_operand(self):
        rng = np.random.default_rng(31082)
        a = rng.uniform(-1,1,(137,79)).astype('f4')
        left = rng.uniform(-1,1,(137,62)).astype('f4')
        right = rng.uniform(-1,1,(79,37)).astype('f4')
        for got,ref in [(project(a,left),left.astype('f8').T@a),
                        (project(right,a.T),a.astype('f8')@right)]:
            self.assertEqual(got.shape,ref.shape)
            self.assertLess(np.linalg.norm(got-ref)/np.linalg.norm(ref),2e-7)

    def test_cancellation(self):
        a,q = inputs(1024,16,True)
        ref = q.astype('f8').T@a.astype('f8')
        self.assertLess(np.max(np.abs(project(a,q)-ref)),5e-11)

    def test_float_planes(self):
        x = np.array([[-2.,-1.,-1/32,0.,1/32,1.,2.]],dtype='f4')
        planes = expand(x,10)
        self.assertEqual(planes.dtype, np.float32)
        self.assertLessEqual(np.max(np.abs(planes[0])),32)
        self.assertLessEqual(np.max(np.abs(planes[1:])),16)
        weights = np.array([2.0**(-4-5*i) for i in range(10)])
        np.testing.assert_array_equal(np.tensordot(weights,planes,1),x)
        a,q = inputs(1024,16,True)
        ref=q.astype('f8').T@a.astype('f8')
        self.assertLess(np.max(np.abs(project(a,q,10)-ref)),5e-11)
        with self.assertRaises(ValueError):
            expand(x,5)

    def test_float_dot_bound_across_exponents(self):
        # A normalized binary32 value can contribute on at most six planes.
        # Sample signs, exact powers, ties, subnormals and mantissa boundaries.
        rng = np.random.default_rng(59102)
        base = np.r_[1.,np.nextafter(np.float32(2),np.float32(1)),
                     1.5,rng.uniform(1,2,128)].astype('f4')
        exps = np.arange(-149,1)
        x = np.ldexp(base[:,None],exps).astype('f4')
        x = np.r_[-x,x].reshape(-1)
        q = expand(x,10)
        self.assertLessEqual(int(np.max(np.count_nonzero(q,axis=0))),6)
        self.assertEqual(float(np.max(np.abs(q[6:,q[0]!=0]),initial=0)),0.)
        other = np.abs(q[:,::-1])
        q = np.abs(q)
        for t in range(10):
            v = (q[:t+1]*other[t::-1]).sum(axis=0)
            self.assertLessEqual(float(v.max())*8192,2**24)

    def test_bad_dimension_and_range(self):
        a = np.ones((5,2),'f4')
        with self.assertRaises(ValueError):
            project(a,a[:4])
        with self.assertRaises(ValueError):
            expand(3*a)


if __name__=='__main__':
    unittest.main()
