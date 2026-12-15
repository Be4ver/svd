"""Use the unmodified Run/Parse functions in a persistent ACL process.
First argument names the general library build. Second names the square
library build and output directory. Pass the host source directory as a
third argument when the candidate has a different dispatch policy.
"""

import sys
import os
import subprocess
from pathlib import Path

build = Path(sys.argv[1])
target = Path(sys.argv[2]) if len(sys.argv) > 2 else build
target.mkdir(exist_ok=True)
cpp = target / "replay.cpp"
source = Path(sys.argv[3]) if len(sys.argv) > 3 else Path("src")
src = (source / "main.cpp").read_text()
cpp.write_text(
    src[: src.index("int main(")].replace(
        "    Runtime runtime(c.device);",
        '    static Runtime runtime(c.device); if (runtime.device != c.device) throw std::runtime_error("device mismatch");',
    )
    + """
#include <sstream>
int main() {
    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream stream(line);
        std::vector<std::string> args{"replay"};
        for(std::string s; stream >> s;) args.push_back(s);
        std::vector<char*> ptrs;
        for(auto& s : args) ptrs.push_back(s.data());
        try { Run(Parse(ptrs.size(), ptrs.data())); }
        catch(const std::exception& e) { std::cerr << e.what() << std::endl; return 1; }
        std::cout << "DONE" << std::endl;
    }
}
"""
)
cann = Path(os.environ["ASCEND_HOME_PATH"])
libs = [
    "-l" + s
    for s in "ascendcl runtime register error_manager profapi ge_common_base ascendalog mmpa dl ascend_dump c_sec".split()
]
subprocess.run(
    [
        "g++",
        "-O3",
        "-DNDEBUG",
        "-std=gnu++17",
        "-I" + str(source),
        "-I" + str(target / "include/batched_gesvdj_square_kernel"),
        "-I" + str(cann / "include"),
        "-I" + str(build / "include/batched_gesvdj_kernel"),
        "-I" + str(cann / "compiler/tikcpp/tikcfw"),
        str(cpp),
        "-o",
        str(target / "replay"),
        "-L" + str(cann / "lib64"),
        str(build / "lib/libbatched_gesvdj_kernel.a"),
        str(target / "lib/libbatched_gesvdj_square_kernel.a"),
        *libs,
    ],
    check=True,
)
