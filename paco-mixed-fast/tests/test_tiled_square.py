"""Small host tests for tiled square identities and projection stripe lifetimes."""
import unittest
import numpy as np

from benchmark_aspect import parse_variant,verify_variant
from check_tiled_square import tiled_qr
from reference_projection import project


class TiledSquareTest(unittest.TestCase):
    def test_four_tile_workspace(self):
        # Poison a panel's *entire* slot where the implementation borrows it.
        # A latent dependence on the expired matrix must show up at that step.
        n=64
        rng=np.random.default_rng(658)
        source=rng.uniform(-.5,.5,size=(n,n)).astype('f4')
        slots=[np.full_like(source,np.nan) for _ in range(3)]
        block=lambda i: 2-i%3
        for rep in range(2):
            slots[0][:]=source
            q,b=tiled_qr(source,n//4)
            slots[1][:]=q
            slots[2][:]=b
            right=np.linalg.svd(b.astype('f2').astype('f8'),full_matrices=False)[2].astype('f4')
            for i in range(8):
                current,free=block(i),block(i+1)
                left=block(i-1) if i else 1
                np.testing.assert_array_equal(slots[current],b)
                np.testing.assert_array_equal(slots[left],q)
                work=slots[current]@(slots[current] if i else right).T
                panel=free if i else current
                slots[panel].fill(np.nan)
                local,_=tiled_qr(work,n//4)
                if i:
                    slots[free][:]=local.T@slots[current]
                    b=local.T@b
                slots[current][:]=slots[left]@local
                q=q@local
                if not i:
                    slices=np.array_split(slots[current],8,axis=1)
                    slots[free][:]=np.vstack([project(slots[0],x) for x in slices])
                    b=project(source,q)
                np.testing.assert_array_equal(slots[current],q)
                np.testing.assert_array_equal(slots[free],b)
                self.assertTrue(np.isfinite(b).all() and np.isfinite(q).all())
                self.assertLess(np.linalg.norm(q@b-source)/np.linalg.norm(source),1e-5)
                self.assertNotIn(block(i+2),(current,free))

    def test_local_qr_reconstruction(self):
        rng=np.random.default_rng(659)
        for n in (48,64):
            x=rng.normal(size=(n,n)).astype('f4')
            for a in (x,np.eye(n,dtype='f4'),x*np.arange(n,dtype='f4')):
                q,r=tiled_qr(a,16)
                self.assertLess(np.linalg.norm(a-q@r)/np.linalg.norm(a),4e-6)
                self.assertLess(np.linalg.norm(q.T@q-np.eye(n))/np.sqrt(n),4e-6)
                self.assertFalse(np.any(np.tril(r,-1)))

    def test_long_digit_contractions(self):
        # Full length, few outputs. The exact-dot bound depends on K only.
        rng=np.random.default_rng(660)
        for k in (12288,16384):
            a=rng.uniform(-1,1,size=(k,3)).astype('f4')
            l=rng.uniform(-1,1,size=(k,8)).astype('f4')
            a[:,0]=np.float32(-1)
            l[:,0]=np.float32(-1)
            for d in (6,7):
                full=project(a,l,d)
                stripes=np.vstack([project(a,l[:,j:j+1],d) for j in range(8)])
                np.testing.assert_array_equal(full,stripes)
                exact=l.astype('f8').T@a.astype('f8')
                self.assertEqual(full[0,0],k)
                np.testing.assert_allclose(full,exact,rtol=2e-6,atol=2e-5)
            with self.assertRaises(ValueError):
                project(a,l,10)
        with self.assertRaises(ValueError):
            project(np.ones((16385,1),'f4'),np.ones((16385,1),'f4'),7)

    def test_selection(self):
        _,flags=parse_variant('stripe=--preset aspect --square-tiles 4 --square-stripes 8')
        meta=dict(preset='aspect',square_tiles=4,square_stripes=8,rows=16384,cols=16384,
                  tsqr_leaf_rows=0,local_qr_per_factor=6,qr_preprocess=True,qr_row_norm_order=False,
                  basis_input_transposed=False,stage3_reuse_output_norms=True,b_rows=0,
                  refresh_after=1,square_tile_storage=True)
        verify_variant(meta,flags)
        for changed in (dict(square_tiles=3),dict(square_stripes=0),dict(square_tile_storage=False),
                        dict(refresh_after=2),dict(local_qr_per_factor=3),dict(cols=8192)):
            with self.assertRaises(ValueError):
                verify_variant(dict(meta,**changed),flags)


if __name__=='__main__':
    unittest.main()
