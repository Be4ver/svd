import unittest
import numpy as np
from right_vectors import right_errors, check_positive_rows


class TestRightVectors(unittest.TestCase):
    def test_legacy_mask_hides_a_missing_positive_direction(self):
        v=np.eye(4,dtype=np.float32)[None]
        v[0,3]=0.
        s=np.array([[1.,.5,1.e-6,1.e-8]],dtype=np.float32)
        a=right_errors(s,v)
        self.assertEqual(a['vt_active_orth_max'],0.)
        self.assertEqual(a['vt_orth_max'],.5)
        self.assertEqual(a['missing_positive_rows'],1)
        self.assertEqual(a['matrices_missing_positive_rows'],1)
        with self.assertRaises(ValueError):
            check_positive_rows(a)

    def test_exact_zeros_and_positive_rows_are_distinct(self):
        v=np.eye(2,dtype=np.float32)[None]
        v[0,-1]=0.
        s=np.array([[1.,0.]],dtype=np.float32)
        a=right_errors(s,v)
        check_positive_rows(a)
        self.assertEqual(a['zero_sigma'],1)
        self.assertEqual(a['zero_vt_rows'],1)
        self.assertAlmostEqual(a['vt_orth_max'],2.**-.5)
        self.assertEqual(a['missing_positive_rows'],0)

    def test_unpermuted_rotated_rows_are_compared_in_svd_order(self):
        n=8
        s=np.tile(np.geomspace(1.,1.e-10,n),(257,1)).astype(np.float32)
        vt=np.tile(np.eye(n,dtype=np.float32),(len(s),1,1))
        order=np.tile(np.arange(n-1,-1,-1),(len(s),1))
        b=(s[:,:,None]*vt)[:,::-1,:]
        a=right_errors(s,vt,b,order)
        check_positive_rows(a)
        self.assertEqual(a['vt_orth_mean'],0.)
        self.assertEqual(a['vt_rotated_row_rel_max'],0.)
        b[-1,0]=0.
        self.assertEqual(right_errors(s,vt,b,order)['vt_rotated_row_rel_max'],1.)
        order[-1,-1]=1
        with self.assertRaises(ValueError):
            right_errors(s,vt,b,order)

    def test_wrong_unit_vector_and_nonfinite_are_detected(self):
        s=np.ones((2,4),dtype=np.float32)
        v=np.tile(np.eye(4,dtype=np.float32),(2,1,1))
        v[-1,-1]*=.5
        with self.assertRaises(ValueError):
            check_positive_rows(right_errors(s,v))
        v[0,-1,-1]=np.inf
        with self.assertRaises(ValueError):
            right_errors(s,v)


if __name__=='__main__':
    unittest.main()
