"""Check that the output validator binds each right vector to its singular value."""
from pathlib import Path
import json
import tempfile
import unittest

import numpy as np

from run_npu import validate
from run_rectangular_qr import check
from verify_shape_support import validate as validate_shape


class OutputValidationTest(unittest.TestCase):
    def test_shape_probes_reject_wrong_right_vectors(self):
        a = np.diag([3., 2., 1.]).astype(np.float32)
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            a.tofile(out / 'B_rot.bin')
            np.array([3., 2., 1.], np.float32).tofile(out / 'sigma.bin')
            np.eye(3, dtype=np.float32).tofile(out / 'Vt.bin')
            validate_shape(a, out, False, np.array([3., 2., 1.]))
            np.eye(3, dtype=np.float32)[::-1].copy().tofile(out / 'Vt.bin')
            with self.assertRaises(AssertionError):
                validate_shape(a, out, False, np.array([3., 2., 1.]))

    def test_shape_probes_reject_wrong_orthogonal_q(self):
        a = np.diag([3., 2., 1.]).astype(np.float32)
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            a.tofile(out / 'B_rot.bin')
            np.array([3., 2., 1.], np.float32).tofile(out / 'sigma.bin')
            np.eye(3, dtype=np.float32).tofile(out / 'Vt.bin')
            np.arange(3, dtype=np.int32).tofile(out / 'Q_order.bin')
            np.eye(3, dtype=np.float32).tofile(out / 'Q.bin')
            validate_shape(a, out, True, np.array([3., 2., 1.]))
            np.eye(3, dtype=np.float32)[::-1].copy().tofile(out / 'Q.bin')
            with self.assertRaises(AssertionError):
                validate_shape(a, out, True, np.array([3., 2., 1.]))

    def test_rectangular_wrong_vectors_without_q_are_rejected(self):
        a = np.array([[[3., 1., 0.], [0., 1., 2.]]], np.float32)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            a.tofile(output / "B_rot.bin")
            np.linalg.svd(a, compute_uv=False).astype(np.float32).tofile(output / "sigma.bin")
            np.eye(3, dtype=np.float32)[:2].tofile(output / "Vt.bin")
            (output / "metrics.json").write_text(json.dumps(dict(
                qr_preprocess=True, jacobi_rows=2, rows=2, cols=3,
                converged=True, stream_ms=[1.], sweeps=1)))
            with self.assertRaises(AssertionError):
                check(a, output, False)

    def test_large_matrix_wrong_vector_order_is_rejected(self):
        # The Frobenius norm grows with rank and can hide wrong eigenpairs.
        # At this size even reversing all right vectors passed the old check.
        n = 1536
        diagonal = np.linspace(1, 2, n, dtype=np.float32)
        a = np.diag(diagonal)[None]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            a.tofile(output / "B_rot.bin")
            diagonal[::-1].copy().tofile(output / "sigma.bin")
            np.eye(n, dtype=np.float32).tofile(output / "Vt.bin")
            with self.assertRaises(AssertionError):
                validate(a, output)

    def test_swapped_right_vectors_are_rejected(self):
        a = np.diag([3.0, 1.0]).astype(np.float32)[None]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            a.tofile(output / "B_rot.bin")
            np.array([[3.0, 1.0]], np.float32).tofile(output / "sigma.bin")
            np.eye(2, dtype=np.float32)[None].tofile(output / "Vt.bin")
            validate(a, output)
            np.eye(2, dtype=np.float32)[::-1].copy()[None].tofile(output / "Vt.bin")
            with self.assertRaises(AssertionError):
                validate(a, output)


if __name__ == "__main__":
    unittest.main()
