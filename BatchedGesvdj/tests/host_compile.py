"""Build one host-only contract test in its own temporary directory."""
from pathlib import Path
import shutil
import subprocess
import unittest


def compile_and_run(src, directory):
    root = Path(__file__).resolve().parents[1]
    out = Path(directory) / "test.exe"
    msvc = shutil.which("cl.exe")
    if msvc:
        cmd = [msvc, "/nologo", "/utf-8", "/EHsc", "/std:c++17",
               f"/I{root}", str(src), f"/Fe{out}"]
    else:
        cxx = shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
        if not cxx:
            raise unittest.SkipTest("host C++ compiler is unavailable")
        cmd = [cxx, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-pthread",
               "-I", str(root), str(src), "-o", str(out)]
    subprocess.run(cmd, cwd=directory, check=True)
    subprocess.run([str(out)], cwd=directory, check=True)
