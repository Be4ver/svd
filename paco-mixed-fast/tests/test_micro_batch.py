"""CPU contract tests for the batched AIV benchmark and independent signs."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from benchmark_micro_batch import entries, reference
from check_tail_panels import panels


class MixedBatch(unittest.TestCase):
    def test_complete_panels_keep_companions(self):
        for n,width in ((8,16),(16,16),(24,8),(32,8)):
            hop=40*width
            # Two choices inside a single cyclic group, then one in the next.
            hard=[0,40*(width-1),hop+39]
            ids,w=panels(4*hop,n,hard)
            self.assertEqual(w,width)
            self.assertEqual(len(set(ids)),hop)
            self.assertEqual(len(ids),hop)
            self.assertEqual((ids,w),panels(4*hop,n,list(reversed(hard))))
            for j in hard:
                t=ids.index(j)
                start=j//hop*hop+j%40
                self.assertEqual(t//40,(j-start)//40)
                self.assertEqual(ids[t%40::40],list(range(start,start+hop,40)))

    def test_reject_partial_or_too_few_panels(self):
        for size,index in ((641,640),(639,0)):
            with self.assertRaises((ValueError,RuntimeError)):
                panels(size,8,[index])

    def test_factor_pairing(self):
        s=np.tile(np.geomspace(1.,1e-6,8),(259,1))
        u=np.tile(np.eye(8),(259,1,1))
        vt=u.copy()
        x=u*s[:,None,:]
        s[0]=0.
        x[0]=0.
        a=reference(x,s,-u,-vt)
        self.assertEqual(a['zero_inputs'],1)
        for k in ('s','smin_rel','u','vt_joint','u_orth','vt_orth','reconstruction'):
            self.assertLess(a[k+'_max'],1e-12)
        vt[-1,-1]*=-1
        wrong=reference(x,s,u,vt)
        self.assertAlmostEqual(wrong['vt_joint_max'],2)
        self.assertLess(wrong['reconstruction_max'],2.1e-6)
        self.assertEqual(wrong['u_max'],0)

    def test_smallest_singular_value(self):
        s=np.array([[1.,2e-8],[1.,1e-9]])
        u=np.repeat(np.eye(2)[None],2,axis=0)
        x=u*s[:,None,:]
        broken=s.copy()
        broken[0,-1]=0
        a=reference(x,broken,u,u)
        self.assertEqual(a['s_max'],1)
        self.assertEqual(a['smin_rel_p50'],.5)
        self.assertLess(a['reconstruction_max'],3e-8)

    def test_boundary_grid(self):
        for edges,size,widths in ((True,20,{2,39,40,41,81}),(False,64,{96,192,384,768})):
            cases=list(entries(SimpleNamespace(edges=edges,mid=not edges)))
            self.assertEqual(len({c['case_id'] for c in cases}),size)
            self.assertEqual({c['batch'] for c in cases},widths)
            for r in cases:
                count=r['batch']
                lanes=min(count,40)
                owners=[list(range(i,count,lanes)) for i in range(lanes)]
                self.assertEqual(sorted(j for owner in owners for j in owner),list(range(count)))
                self.assertLessEqual(max(map(len,owners))-min(map(len,owners)),1)


if __name__=='__main__':
    unittest.main()
