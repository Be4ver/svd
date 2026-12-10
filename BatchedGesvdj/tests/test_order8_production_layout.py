"""Compile and execute the Order8 UB and width contracts on the host."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parents[1]
compiler = shutil.which('g++') or shutil.which('clang++') or shutil.which('c++')
assert compiler, 'a host C++ compiler is required'
source = r'''
#include "small_path_contract.hpp"
#include <cassert>
using namespace batched_gesvdj;
int main() {
    static_assert(SmallResidentOrder8LayoutFitsUb(), "Order8 live UB ranges overlap");
    for (int cols : {8, 16, 24, 32}) {
        for (int policy = 0; policy < 4; ++policy) {
            const int width = SmallResidentTailWidth(8, cols, policy);
            assert(width == 16);
            for (int count = 1; count <= width; ++count) {
                int padded = SmallResidentPaddedWidth(8, count, 0, policy);
                assert(padded >= count && padded <= width);
                if (count == 1 && (policy & 1)) assert(padded == 1);
                else if (count <= 4 && (policy & 2)) assert(padded == 4);
                else assert(padded == ((count + 7) / 8) * 8);
                const auto sort = SmallSort32Workspace(count);
                assert(sort.totalFloats == count * 192);
                // Inputs, indices, interleaved outputs, and extracted arrays
                // must occupy separate half-open ranges.
                assert(sort.inputIndexOffsetFloats >= sort.keyOffsetFloats + count * 32);
                assert(sort.sortedOffsetFloats >= sort.inputIndexOffsetFloats + count * 32);
                assert(sort.valueOffsetFloats >= sort.sortedOffsetFloats + count * 64);
                assert(sort.sortedIndexOffsetFloats >= sort.valueOffsetFloats + count * 32);
            }
        }
    }
    for (int width : {4, 8, 16, 24, 32}) {
        const int values = 4 * width;
        for (int out = 0; out < 2 * values; ++out) {
            int src = SmallResidentNormRingSourceIndex(4, width, values, out);
            assert(src >= 0 && src < 2 * values);
        }
    }
}
'''

import unittest

class Order8LayoutTest(unittest.TestCase):
    def test_live_ranges_widths_and_norm_permutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / 'contract.cpp'
            src.write_text('#include <initializer_list>\n' + source)
            exe = Path(tmp) / 'contract.exe'
            subprocess.run([compiler, '-std=c++17', '-Wall', '-Wextra', '-Werror',
                            '-I', str(root), str(src), '-o', str(exe)], check=True)
            subprocess.run([str(exe)], check=True)
        print('ORDER8_LAYOUT_PASS')
