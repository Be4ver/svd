from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class BlockSelectionTests(unittest.TestCase):
    def test_boundaries_and_override(self):
        source = (ROOT / "main.cpp").read_text()
        self.assertIn('std::string(value) == "auto"', source)
        with tempfile.TemporaryDirectory() as tmp:
            obj = Path(tmp) / "block_selection.obj"
            subprocess.run(["g++", "-std=c++17", "-I", str(ROOT),
                            str(ROOT / "tests/block_selection_test.cpp"), "-o", str(obj)], check=True)
            subprocess.run([str(obj)], check=True)
            self.assertTrue(obj.is_file())


if __name__ == "__main__":
    unittest.main()
