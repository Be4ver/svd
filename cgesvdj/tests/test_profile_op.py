import tempfile
import unittest
from pathlib import Path

from profile_op import validate


class TestProfileOp(unittest.TestCase):
    def test_exit_zero_does_not_certify_profile(self):
        self.assertFalse(validate("0 success, 1 failed", [], 0)["valid"])

    def test_mix_export(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "PipeUtilization.csv"
            path.write_text("block_id,aic_time(us),aic_cube_ratio,aiv_time(us),aiv_vec_ratio,\n"
                            "0,20,0.2,NA,NA,\n0,NA,NA,20,0.1,\n")
            log = "All task success. Save profiling data with metric [PipeUtilization] success."
            result = validate(log, [path], 0)
            self.assertTrue(result["valid"])
            self.assertEqual(result["engines"]["AIC"]["mean"]["aic_cube_ratio"], 0.2)
            self.assertFalse(validate(log, [], 0)["valid"])
            self.assertFalse(validate(log, [path], 1)["valid"])
            path.write_text("aic_time(us),aiv_time(us),\nNaN,20,\n")
            self.assertFalse(validate(log, [path], 0)["valid"])


if __name__ == "__main__":
    unittest.main()
