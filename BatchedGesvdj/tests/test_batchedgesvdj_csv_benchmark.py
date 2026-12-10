import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import benchmark_batchedgesvdj_csv as bench


class BatchedGesvdjCsvBenchmarkTest(unittest.TestCase):
    def test_only_fp32_matrices_up_to_order_32_are_benchmarked(self):
        base = {"m": "32", "n": "24", "batch": "1", "cond": "1000", "dtype": "float32"}
        self.assertTrue(bench.is_supported_case(base))
        self.assertFalse(bench.is_supported_case({**base, "m": "33"}))
        self.assertFalse(bench.is_supported_case({**base, "dtype": "float64"}))

    def test_speedup_uses_existing_gpu_time_divided_by_npu_time(self):
        self.assertEqual(bench.speedup(12.0, 3.0), 4.0)
        self.assertIsNone(bench.speedup(12.0, None))
        self.assertIsNone(bench.speedup(12.0, 0.0))

    def test_mode_order_is_stable_for_string_case_ids(self):
        self.assertEqual(bench.mode_order("smoke1"), bench.mode_order("smoke1"))
        self.assertEqual(set(bench.mode_order("smoke1")), {True, False})

    def test_timing_requires_complete_converged_batch_and_uses_ten_post_warmups(self):
        metrics = {
            "completed_matrices": 8,
            "converged": True,
            "stream_ms": [90.0, 80.0, 70.0] + [float(x) for x in range(1, 11)],
        }
        self.assertEqual(bench.extract_npu_time(metrics, batch=8, warmups=3, repeats=10), 1.0)
        metrics["converged"] = False
        self.assertIsNone(bench.extract_npu_time(metrics, batch=8, warmups=3, repeats=10))
        metrics["converged"] = True
        metrics["completed_matrices"] = 7
        self.assertIsNone(bench.extract_npu_time(metrics, batch=8, warmups=3, repeats=10))

    def test_measurements_append_four_columns_without_changing_unsupported_rows(self):
        rows = [
            {"case_id": "0", "m": "32", "n": "32", "batch": "8", "cond": "1000", "dtype": "float32",
             "time_withU_ms": "12", "time_noU_ms": "8", "keep": "original"},
            {"case_id": "1", "m": "64", "n": "64", "batch": "8", "cond": "1000", "dtype": "float32",
             "time_withU_ms": "22", "time_noU_ms": "18", "keep": "untouched"},
        ]
        results = {"0": {"withU_ms": 3.0, "noU_ms": 2.0}}
        headers, updated = bench.apply_measurements(rows, results)

        self.assertEqual(headers[-4:], list(bench.NPU_COLUMNS))
        self.assertEqual(float(updated[0]["npu_batchedgesvdj_withU_ms"]), 3.0)
        self.assertEqual(float(updated[0]["speedup_batchedgesvdj_withU"]), 4.0)
        self.assertEqual(float(updated[0]["npu_batchedgesvdj_noU_ms"]), 2.0)
        self.assertEqual(float(updated[0]["speedup_batchedgesvdj_noU"]), 4.0)
        self.assertEqual(updated[1]["keep"], "untouched")
        self.assertTrue(all(updated[1][name] == "" for name in bench.NPU_COLUMNS))


if __name__ == "__main__":
    unittest.main()
