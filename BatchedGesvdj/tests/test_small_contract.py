from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class SmallPathContractTest(unittest.TestCase):
    def test_small_dispatch_and_queue_tail_contract(self):
        compiler = shutil.which('g++') or shutil.which('clang++') or shutil.which('c++')
        if compiler is None:
            self.skipTest('host C++ compiler is unavailable')
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / 'small_contract'
            subprocess.run([
                compiler, '-std=c++17', '-Wall', '-Wextra', '-Werror',
                '-I', str(ROOT), str(ROOT / 'tests' / 'small_contract_cli.cpp'),
                '-o', str(exe),
            ], check=True)
            result = subprocess.run([str(exe)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == '__main__':
    unittest.main()
