"""Verify the public unsorted-Q/B convention with a nonidentity singular order."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
from validate_mixed import verify


class OutputOrderTest(unittest.TestCase):
    def test_b_rot_uses_physical_q_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            a=np.diag(np.array([1,2,3],dtype=np.float32))
            order=np.array([2,1,0],dtype=np.int32)
            np.array([3,2,1],dtype=np.float32).tofile(out/'sigma.bin')
            np.eye(3,dtype=np.float32)[order].tofile(out/'Vt.bin')
            np.eye(3,dtype=np.float32).tofile(out/'Q.bin')
            order.tofile(out/'Q_order.bin')
            a.tofile(out/'B_rot.bin')
            accuracy=verify(a,out,np.array([3.,2.,1.]))
            self.assertEqual(accuracy['qa_b_rot'],0.)
            self.assertEqual(accuracy['recon'],0.)


if __name__=='__main__': unittest.main()
