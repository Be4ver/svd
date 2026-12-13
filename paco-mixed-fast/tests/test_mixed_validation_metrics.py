import tempfile
import unittest
from pathlib import Path

import numpy as np

from validate_mixed import verify


class MixedValidationMetricsTest(unittest.TestCase):
    def write_identity_outputs(self, output: Path, b_rot: np.ndarray) -> None:
        np.eye(2, dtype=np.float32).tofile(output / "Q.bin")
        np.eye(2, dtype=np.float32).tofile(output / "Vt.bin")
        np.ones(2, dtype=np.float32).tofile(output / "sigma.bin")
        np.array([0, 1], dtype=np.int32).tofile(output / "Q_order.bin")
        b_rot.astype(np.float32).tofile(output / "B_rot.bin")

    def test_reports_q_times_a_residual_against_b_rot(self) -> None:
        a = np.eye(2, dtype=np.float32)
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            self.write_identity_outputs(output, np.eye(2, dtype=np.float32))
            metrics = verify(a, output, np.ones(2, dtype=np.float64))
            self.assertEqual(metrics["qa_b_rot"], 0.0)

    def test_detects_b_rot_that_disagrees_with_q_times_a(self) -> None:
        a = np.eye(2, dtype=np.float32)
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            self.write_identity_outputs(output, np.zeros((2, 2), dtype=np.float32))
            metrics = verify(a, output, np.ones(2, dtype=np.float64), limit=None)
            self.assertGreater(metrics["qa_b_rot"], 0.5)


if __name__ == "__main__":
    unittest.main()
