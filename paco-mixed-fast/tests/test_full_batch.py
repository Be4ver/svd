"""Check whole-batch diagnostics on CPU, including the 256 / 40 remainder."""
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from check_full_batch import distribution, grouped_members, historical_hash
from profile_full_batch import actors
from check_two_suffix import plan


class FullBatch(unittest.TestCase):
    def test_cyclic_groups(self):
        for n in (8,16,24,32):
            self.assertEqual(grouped_members(n,256),256 if n==8 else 208)
            for b in (2,39,40,41,80,81,119,120,161,255,256,257,319,321,1025,2048):
                width=8 if n==8 else 4
                count=0
                for i in range(40):
                    ids=range(i,b,40)
                    for j in range(0,len(ids),width):
                        piece=ids[j:j+width]
                        count+=len(piece) if len(piece)>=3 else 0
                self.assertEqual(grouped_members(n,b),count)

    def test_short_suffix(self):
        for n in (8,16,24,32):
            for b in (40,41,64,80,81,120,160,192,200,240,256,320,321,384,512,768,1024):
                layout=plan(n,b)
                self.assertEqual(layout['grouped']+layout['single'],b)
                self.assertEqual(grouped_members(n,b)+2*layout['pairs'],layout['grouped'])
            self.assertEqual(plan(n,64),dict(pairs=24,single=16,grouped=48,capacity=2))
            self.assertEqual(plan(n,81)['pairs'],39)
            self.assertEqual(plan(n,256)['pairs'],0 if n==8 else 24)
            self.assertEqual(plan(n,256)['grouped'],256)

    def test_simulator_team(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'instructions.csv'
            p.write_text('pipe,instr,call_count\nVECTOR,VMUL,12\nSCALAR,BAR,3\n')
            files={f'core{i}.veccore{j}':p for i in range(20) for j in (0,1)}
            text='Profiling data parse finished\n'
            text+=''.join(f'{n} 2.30 1.66\n' for n in files)
            rows=actors(text,files)['actors']
            self.assertEqual(len(rows),40)
            self.assertTrue(all(r['barriers']==3 and r['pipes']['VECTOR']==12 for r in rows))
            with self.assertRaises(ValueError):
                actors(text+'core0.veccore0 2.30 1.66\n',files)
            with self.assertRaises(ValueError):
                actors(text.replace('1.66','2.31'),files)
            files.pop('core0.veccore0')
            with self.assertRaises(ValueError):
                actors(text,files)

    def test_history_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            for name,payload in [('sigma',b'1'),('Vt',b'v'),('B_rot',b'b'),
                                 ('Q',b'q'),('Q_order',b'o'),('other',b'ignore')]:
                (path/(name+'.bin')).write_bytes(payload)
            self.assertEqual(historical_hash(path),hashlib.sha256(b'1vbqo').hexdigest())

    def test_joint_sign_and_loss(self):
        # Test across the 128 and 256 matrix validation chunk boundaries.
        eye=np.eye(8,dtype=np.float32)
        v=np.tile(eye,(257,1,1))
        u=v.copy()
        s=np.tile(np.exp2(-np.arange(8,dtype=np.float32)*4),(257,1))
        x=u*s[:,None,:]
        v[0,-1]*=-1
        u[0,:,-1]*=-1
        v[1,-1]*=-1
        v[128,-1]=0
        s[256,-1]*=2.
        stats,d,rows=distribution(x,s,u,v)
        self.assertEqual(d['vt_joint_max']['over_pct'],[1,128])
        self.assertEqual(d['smin_rel_max']['over_pct'],[256])
        self.assertEqual(d['smin_rel_max']['worst'],256)
        self.assertEqual(rows['missing_in'],[128])
        self.assertEqual(rows['historical_smin_max'],1.)
        self.assertEqual(rows['positive_nonunit'],1)
        self.assertEqual(stats['vt_joint_max'],2.)
        self.assertLess(stats['reconstruction_max'],1e-7)


if __name__=='__main__':
    unittest.main()
