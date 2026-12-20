"""CPU checks for the singular-vector trial, separate from CAModel."""
import unittest
import numpy as np
from check_tail_vectors import f32, trial


class TrialVectors(unittest.TestCase):
    def test_known_leading_error(self):
        for n in (8,16,24,32):
            with self.subTest(n=n):
                s=f32(np.geomspace(1.,1.e-8,n))
                a=np.diag(s)
                u=np.eye(n)
                v=np.eye(n)
                u[0,-1]=2.**-23
                v[0,-1]=-2.**-24
                # A single simultaneous step uses the original partner:
                # each leading component retains s_min times the other one.
                expect_l,expect_v=np.eye(n),np.eye(n)
                expect_l[0,-1]=s[-1]*v[0,-1]
                expect_v[0,-1]=s[-1]*u[0,-1]
                for k in (0,1,4):
                    l,r=trial(a,s,u,v.T,k)
                    np.testing.assert_array_equal(l,expect_l)
                    np.testing.assert_array_equal(r,expect_v.T)

    def test_no_change_for_resolved_modes_and_nullspace(self):
        s=np.array([1.,.5,.25,.125,.0625,.03125,1./1024,0.])
        u=np.eye(8)
        u[0,6:]=2.**-22
        l,r=trial(np.diag(s),s,u,np.eye(8),4)
        np.testing.assert_array_equal(u,l)
        np.testing.assert_array_equal(np.eye(8),r)

    def test_refuses_oversized_corruption(self):
        a=np.diag([1.,.5,.25,.125,.0625,.03125,1./1024,2.**-26])
        u=np.eye(8)
        u[0,-1]=2.**-10
        l,r=trial(a,np.diag(a),u,np.eye(8),4)
        np.testing.assert_array_equal(l,u)
        target=np.eye(8)
        target[-1,0]=a[-1,-1]*u[0,-1]
        np.testing.assert_array_equal(r,target)

    def test_mixed_signs_and_limits(self):
        rng=np.random.default_rng(607)
        for m,n in ((32,32),(41,24),(127,32)):
            v=np.linalg.qr(rng.normal(size=(n,n)))[0]
            u=np.linalg.qr(rng.normal(size=(m,n)))[0]
            s=np.geomspace(1.,1.e-8,n)
            a=f32((u*s)@v.T)
            l,s,vt=map(f32,np.linalg.svd(a,full_matrices=False))
            sign=np.where(np.arange(n)%2,1.,-1.)
            l*=sign
            vt*=sign[:,None]
            for k in (0,1,4):
                left,right=trial(a,s,l,vt,k)
                for x,y in ((left,l),(right.T,vt.T)):
                    np.testing.assert_array_equal(x,f32(x))
                    np.testing.assert_array_equal(x[:,:n-8],y[:,:n-8])
                    self.assertLessEqual(np.linalg.norm(x-y,axis=0).max(),2.e-6)
                def err(x,y):
                    return np.array([np.linalg.norm(a@y.T-x*s,axis=0),
                                     np.linalg.norm(a.T@x-y.T*s,axis=0)])
                self.assertTrue((err(left,right)<=err(l,vt)*1.000002+1.e-15).all())


if __name__=='__main__':
    unittest.main()
