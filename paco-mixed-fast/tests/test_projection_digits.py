"""Signed INT8 boundary and truncation checks, independent of CANN."""
import unittest
import numpy as np

from reference_projection import expand, errors, inputs, project


class Radix256(unittest.TestCase):
    def test_exact_carry_and_signed_range(self):
        rng=np.random.default_rng(64128)
        # 0x7f7f80 in the low bytes creates two cascaded +128 carries.
        choices=np.array([0,1,-1,.5/64,-.5/64,127.5/64/256,
                          0x7f7f80/2**30,0x7f7f7f/2**30],dtype='f4')
        raw=rng.uniform(-1,1,20000).astype('f4')
        x=np.r_[raw,choices,np.nextafter(choices,np.float32(1)),
                np.nextafter(choices,np.float32(-1))]
        for large,factor in ((False,64),(True,32)):
            a=x*2 if large else x
            a=np.clip(a,-2,2)
            parts=expand(a,6,large)
            self.assertEqual(parts.dtype,np.dtype('int8'))
            self.assertTrue((parts==-128).any() and (parts==127).any())
            result=np.zeros_like(a,dtype='f8')
            for d in parts:
                result=result*256+d
            np.testing.assert_array_equal(result,np.rint(a.astype('f8')*factor*256**5))
            # Reimplement the forward rounding and FP32 backwards pass.
            x0=a*np.float32(factor)
            planes=[]
            for j in range(6):
                y=np.rint(x0)
                planes.append(y)
                x0=(x0-y)*256
            for j in range(5,0,-1):
                c=(planes[j]-127).clip(0,1)
                planes[j-1]+=c
                planes[j]-=256*c
            np.testing.assert_array_equal(planes,parts)

    def test_high_digit_overflow(self):
        with self.assertRaises(ArithmeticError):
            expand(np.array([2.0],dtype='f4'),6)
        self.assertEqual(expand(np.array([2.0],dtype='f4'),6,True)[0,0],64)
        with self.assertRaises(ValueError):
            expand(np.array([np.nan],dtype='f4'),6)
        with self.assertRaises(ValueError):
            expand(np.array([1.0]),5)

    def test_normalization(self):
        rng=np.random.default_rng(8192)
        a=rng.uniform(-1,1,(129,39)).astype('f4')
        x=rng.uniform(-1,1,(129,17)).astype('f4')
        np.testing.assert_array_equal(project(a,x,6)*4,project(a*2,x*2,6,True))
        for d in (6,7,10):
            self.assertLess(errors(project(a,x,d),x.astype('f8').T@a.astype('f8'))[0],3e-7)

    def test_nearly_cancelling_terms(self):
        a,q=inputs(1024,32,True)
        ref=q.astype('f8').T@a.astype('f8')
        rel,peak=errors(project(a,q,6),ref)
        self.assertLess(rel,1e-4)
        self.assertLess(peak,5e-11)


if __name__=='__main__':
    unittest.main()
