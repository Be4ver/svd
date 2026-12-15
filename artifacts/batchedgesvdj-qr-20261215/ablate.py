"""Compile optional variants and compare no-QR and dense runs with the default."""

import os
from pathlib import Path
import shutil
import subprocess
import sys


def replace_once(file, before, after):
    text = file.read_text()
    assert text.count(before) == 1, before
    file.write_text(text.replace(before, after))


def build(name):
    source = Path("src_" + name)
    source.mkdir()
    for pattern in ("*.hpp", "*.cpp", "CMakeLists.txt"):
        for item in Path("finalsrc").glob(pattern):
            shutil.copy2(item, source / item.name)
    if name == "noqr":
        # Keep the parity layout, fused B/Q, pair order and sparse finish.
        # Return after packing, before constructing the Givens wave offsets.
        loop = "    for (int i = 0; i < N / 2 * count; ++i)"
        replace_once(source / "square_qr.hpp", loop, "    return;\n" + loop)
    elif name == "sparse":
        replace_once(source / "square_rotation.hpp", "(N != 16 || width <= 8) && ", "")
    elif name == "dense":
        # Keep the same QR, norm cache and narrowing, omit sparse passes
        # and the single-matrix early idle test at order 24.
        rotation = source / "square_rotation.hpp"
        for head in (
            "N == 24 && width == 1 && rotations > 0",
            "sparsePanel && active > 0",
        ):
            replace_once(rotation, "if (" + head, "if (false && " + head)
    else:
        raise ValueError(name)
    with Path(name + ".log").open("w") as log:
        for cmd in (
            ["cmake", "-S", source, "-B", name, "-DCMAKE_BUILD_TYPE=Release"],
            [
                "cmake",
                "--build",
                name,
                "--target",
                "batched_gesvdj_square_kernel",
                "--parallel",
                "4",
            ],
            [sys.executable, "runner_new.py", "base", name, source],
        ):
            subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        build(sys.argv[1])
    else:
        subprocess.run(
            [sys.executable, "paired.py", "ablation", "noqr", "dense", "final"],
            env=dict(os.environ, ORDERS="16,24,32", BATCHES="1,64,512,1024,2048"),
            check=True,
        )
