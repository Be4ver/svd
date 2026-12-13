from pathlib import Path
import unittest

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.check_npu7_idle import parse_npu_smi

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


if __name__ == "__main__":
    unittest.main()
