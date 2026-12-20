"""QR partitions, two-stage composition and supplement input ownership."""
import csv
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from benchmark_balance import sha
import benchmark_supplement as supplement
from benchmark_supplement import records, remove_input, verify
from check_tsqr_reference import bounds, model, tsqr


class TallTests(unittest.TestCase):
    def test_tile_partition(self):
        for m,n,lengths in [(16000,128,[8000,8000]),(16384,256,[8192]*2),
                            (32000,256,[8000]*4),(32768,512,[8192]*4),
                            (16448,256,[5504,5504,5440])]:
            self.assertEqual(np.diff(bounds(m,n,8192)).tolist(),lengths)
        for m,n in [(8192,256),(32769,256),(32832,256),(16384,576),(16384,64)]:
            with self.assertRaises(ValueError):
                bounds(m,n,8192)
        with self.assertRaises(ValueError):
            bounds(448,128,256)

    def test_factors(self):
        x=np.random.default_rng(9).normal(size=(576,128)).astype('f')
        q,r=tsqr(x,320)
        self.assertLess(np.linalg.norm(x-q@r)/np.linalg.norm(x),2.e-6)
        self.assertLess(np.linalg.norm(q.T@q-np.eye(128))/np.sqrt(128),2.e-6)
        skipped,other=tsqr(x,320,False)
        self.assertIsNone(skipped)
        self.assertLess(np.linalg.norm(other-r)/np.linalg.norm(r),2.e-6)

    def test_rounded_f32(self):
        rng=np.random.default_rng(100)
        for m,e in ((576,0),(640,4),(1024,8)):
            q=np.linalg.qr(rng.normal(size=(m,128)),mode='reduced')[0]
            v=np.linalg.qr(rng.normal(size=(128,128)))[0]
            x=((q*np.geomspace(1.,10.**-e,128))@v.T).astype('f')
            err=model(x,320)['accuracy']
            self.assertLess(err['s_max'],1.e-5)
            self.assertEqual('cluster_size' in err,e==0)
            self.assertEqual('u_max' in err,e>0)

    def test_resume_preserves_historical_reference(self):
        # On restart the saved record must never replace the history used
        # for the next input or the final export. No device calls here.
        for known in (True,False):
            with self.subTest(known=known),tempfile.TemporaryDirectory() as d:
                root=Path(d)
                raw=root/'source'
                raw.write_bytes(b'fixture')
                a=SimpleNamespace(worker=raw,out=root/'result',spool=root,csv=raw,
                    previous=raw if known else None,modes=['withU','noU'],variant=None)
                rows=[('gen'+k,dict(case_id=k,seed=2108,m=128,n=64)) for k in ('21','22')]
                history={int(k):dict(input_sha256='sha'+k) for k in ('21','22')} if known else {}
                def sample(name,r):
                    return dict(case=name,source_row=r,input_sha256='sha'+r['case_id'],
                                variants={'aspect':{m:dict(metrics={}) for m in a.modes}})
                cases=a.out/'cases'
                cases.mkdir(parents=True)
                (cases/'21.json').write_text(json.dumps(sample(*rows[0])))
                with patch.object(supplement,'Resident') as resident, \
                     patch.object(supplement,'verify',return_value=(root,'sha22')), \
                     patch.object(supplement,'reference',return_value=None), \
                     patch.object(supplement,'matched_group',side_effect=lambda f,*_:f()), \
                     patch.object(supplement,'evaluate',return_value=sample(*rows[1])) as solve, \
                     patch.object(supplement,'export') as export:
                    resident.return_value.digest='worker'
                    supplement.measure(a,rows,'generator',history)
                    self.assertIs(solve.call_args.args[-1],history)
                    self.assertIs(export.call_args.args[-1],history)
                    self.assertEqual(solve.call_count,1)
                    supplement.measure(a,rows,'generator',history)
                    self.assertEqual(solve.call_count,1)
                    self.assertIs(export.call_args.args[-1],history)
                    if known:
                        history[21]['input_sha256']='different'
                        with self.assertRaisesRegex(ValueError,'historical input'):
                            supplement.measure(a,rows,'generator',history)

    def test_large_square_spool_limits(self):
        with tempfile.TemporaryDirectory() as d:
            args=SimpleNamespace(csv=Path(d)/'extra.csv',case_ids=None)
            def write(ns,status):
                with args.csv.open('w',newline='') as f:
                    for i,n in enumerate(ns):
                        row=dict(case_id=i,suite='supplement',m=n,n=n,batch=1,cond_exp=4,
                                 cond=10000,seed=2108,dtype='float32',total_bytes=4*n*n,status=status)
                        if i==0:
                            writer=csv.DictWriter(f,fieldnames=row)
                            writer.writeheader()
                        writer.writerow(row)
            write([12288,16384],'tiled')
            self.assertEqual(len(records(args)),2)
            for ns,status in (([12288],'tsqr'),([16383],'tiled'),([16384]*4,'tiled')):
                write(ns,status)
                with self.assertRaises(ValueError):
                    records(args)
            args.case_ids=[0]
            self.assertEqual(len(records(args)),1)

    def test_staging_ownership(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            case=dict(case_id=42,suite='supplement',m=1024,n=64,batch=1,
                      seed=2108,cond_exp=2,cond=100,dtype='float32',total_bytes=262144)
            a=SimpleNamespace(spool=root,csv=root/'grid.csv',case_ids=None)
            with a.csv.open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=case)
                w.writeheader()
                w.writerow(case)
            (_,row),=records(a)
            folder=root/'42'
            folder.mkdir()
            path=folder/'A_batch.bin'
            path.write_bytes(bytes(case['total_bytes']))
            identity=dict(row=row,generator='gen',sha256=sha(path))
            (folder/'input.json').write_text(json.dumps(identity))
            _,digest=verify(a,row,'gen')
            with self.assertRaises(ValueError):
                remove_input(a,row,'gen','stale')
            self.assertTrue(path.is_file())
            with self.assertRaises(ValueError):
                verify(a,row,'changed')
            remove_input(a,row,'gen',digest)
            self.assertTrue(a.csv.is_file())
            self.assertFalse(folder.exists())


if __name__=='__main__':
    unittest.main()
