"""Host checks of hardware metadata, event units and grouped input verification."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from calibrate_components import KEYS,interpret,platform_settings
from check_micro_packing import differences,fingerprint,hard


class ComponentChecks(unittest.TestCase):
    def test_device_rates_exclude_warmup(self):
        for kind in ('fp32','fp16','int8','copy_mib'):
            n=512 if kind=='copy_mib' else 4096
            r=dict(kind=kind,size=n,warmups=1,all_elements_checked=True,stream_ms=[99]+list(range(1,11)))
            record=interpret(r,kind,n)
            self.assertEqual(record['median_ms'],5.5)
            self.assertEqual(record['maximum_ms'],10)
            if kind=='copy_mib':
                self.assertAlmostEqual(record['payload_GB_per_s'],512*2**20/5.5e6)
                self.assertAlmostEqual(record['read_plus_write_GB_per_s'],2*record['payload_GB_per_s'])
            else:
                self.assertAlmostEqual(record['TOPS' if kind=='int8' else 'TFLOPS'],2*n**3/5.5e9)

    def test_missing_or_failed_probe(self):
        data=dict(kind='int8',size=1024,warmups=1,all_elements_checked=True,stream_ms=[1.]*11)
        for bad in [dict(kind='fp16'),dict(all_elements_checked=False),dict(warmups=0),dict(size=4096),
                    dict(stream_ms=[1]*10),dict(stream_ms=[1]*10+[np.inf]),dict(stream_ms=[0.]*11)]:
            with self.assertRaises(ValueError):
                interpret({**data,**bad},'int8',1024)

    def test_complete_generation(self):
        with TemporaryDirectory() as td:
            path=Path(td)/'platform.ini'
            pairs=dict.fromkeys(KEYS,1)
            pairs.update(ai_core_cnt=20,cube_core_cnt=20,vector_core_cnt=40)
            text=''.join(f'{k}={v}\n' for k,v in pairs.items())
            path.write_text(text)
            self.assertEqual(platform_settings(path)['properties'],pairs)
            for bad in (text+'vector_core_cnt=40\n',text.replace('cube_core_cnt=20',''),
                        text.replace('cube_core_cnt=20','cube_core_cnt=16')):
                path.write_text(bad)
                with self.assertRaises(ValueError):
                    platform_settings(path)

    def test_orthogonal_directions_and_exact_bits(self):
        a=np.ones((5,8),dtype='f4')
        q=np.tile(np.eye(8,dtype='f4'),(5,1,1))
        b=a.copy()
        left=q.copy()
        b[1,4]=np.nextafter(b[1,4],np.float32(2))
        left[0,3,5]=-0.
        d=differences((a,q,q),(b,left,q))
        self.assertAlmostEqual(d['sigma']['max_scaled'],np.finfo('f4').eps)
        self.assertEqual(d['sigma']['first_indices'],[1])
        self.assertEqual(d['u']['first_indices'],[0])
        self.assertEqual(d['u']['max_abs'],0)
        self.assertEqual(d['vt']['different_matrices'],0)

    def test_repeated_difficult_members(self):
        for n in (8,16,24,32):
            count=340
            x=np.tile(np.eye(n,dtype='f4'),(count,1,1))
            x[:,-1,-1]=1/np.arange(1,count+1)
            class Generator:
                @staticmethod
                def generate_batch(*args,**kwargs):
                    return x.copy(),None
            indices=[count-1-i for i in range(8)]
            prior=dict(source=dict(n=n,batch=count,seed=87,cond=10**8),indices=indices,
                       input_sha256=fingerprint(x),subset_sha256=fingerprint(x[indices]))
            z,where=hard(Generator,prior)
            self.assertEqual(len(z),320 if n==8 else 160)
            for j,idx in enumerate(where):
                self.assertTrue(np.array_equal(z[40*j:40*j+8],x[idx]))
                self.assertEqual(sorted(idx),sorted(indices))
                self.assertTrue(np.array_equal(z[40*j+np.roll(np.arange(8),-j)],x[indices]))
            with self.assertRaises(ValueError):
                hard(Generator,dict(prior,input_sha256='0'*64))


if __name__=='__main__':
    unittest.main()
