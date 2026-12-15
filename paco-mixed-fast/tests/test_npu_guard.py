from pathlib import Path
import contextlib
import io
import tempfile
import unittest
from unittest.mock import Mock, patch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.check_npu7_idle import parse_npu_smi
sys.path.insert(0, str(Path(__file__).resolve().parent))
from balance_guard import Occupancy, RetryGroup, exclusive, matched_group

FIXTURES = Path(__file__).parent / "fixtures"


class NpuGuardTests(unittest.TestCase):
    def test_idle_npu7_with_existing_hbm_allocation_is_allowed(self):
        status = parse_npu_smi((FIXTURES / "npu_smi_npu7_idle.txt").read_text())
        self.assertTrue(status.idle)
        self.assertEqual(status.aicore_percent, 0)
        self.assertGreater(status.hbm_used_mib, 0)

    def test_busy_or_ambiguous_npu7_is_rejected(self):
        for name in ("npu_smi_npu7_busy.txt", "npu_smi_npu7_process.txt", "npu_smi_unknown.txt"):
            with self.subTest(name=name):
                self.assertFalse(parse_npu_smi((FIXTURES / name).read_text()).idle)

    def test_process_identification_with_shared_chip_column(self):
        text=(FIXTURES/"npu_smi_npu7_process.txt").read_text()
        self.assertEqual(len(parse_npu_smi(text).processes),1)
        status=parse_npu_smi(text+'\n| 7       0        | 45678  | worker | 220 |\n')
        self.assertFalse(status.idle)
        self.assertEqual(len(status.processes),2)
        self.assertIn('45678',status.processes[1])

    def test_active_worker_cannot_share_the_device(self):
        text=(FIXTURES/"npu_smi_npu7_process.txt").read_text()
        self.assertTrue(exclusive(parse_npu_smi(text),12345))
        self.assertFalse(exclusive(parse_npu_smi(text),1234))
        self.assertFalse(exclusive(parse_npu_smi(text+"\n| 7 0 | 222 | other | 32 |"),12345))
        self.assertFalse(exclusive(parse_npu_smi("unavailable"),12345))
        busy=(FIXTURES/"npu_smi_npu7_busy.txt").read_text()
        self.assertFalse(exclusive(parse_npu_smi(busy),12345))

    def test_transient_allocation_only_in_this_solve(self):
        watch=Occupancy(12345)
        with tempfile.TemporaryDirectory() as tmp, (Path(tmp)/'log').open('a') as log:
            start=log.tell()
            print('error: malloc: 207001',file=log)
            with self.assertRaises(RetryGroup):
                watch.verify(1,log,start)
            pos=log.tell()
            print('other failure',file=log)
            watch.verify(1,log,pos)
            watch.verify(0,log,start)

    @patch('balance_guard.time.sleep')
    def test_repeats_whole_group_only_for_contention(self,sleep):
        run=Mock(side_effect=[RetryGroup('busy'),[2,3,3,2]])
        close=Mock()
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(matched_group(run,io.StringIO(),close),[2,3,3,2])
        self.assertEqual(run.call_count,2)
        close.assert_called_once()
        sleep.assert_called_once()
        fail=Mock(side_effect=RuntimeError('bad result'))
        with self.assertRaises(RuntimeError):
            matched_group(fail,io.StringIO())
        fail.assert_called_once()


if __name__ == "__main__":
    unittest.main()
