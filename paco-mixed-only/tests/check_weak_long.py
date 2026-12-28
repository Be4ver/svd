"""Regress null-space orthogonality on long QR inputs, including transposes."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import verify  # noqa: E402


def cases():
    # The first five inputs exceeded the right-factor orthogonality limit
    # despite small reconstruction errors. Each transpose exercises the same
    # data through column storage instead of row storage.
    for k, h, seed in [(512, 8192, 7), (512, 8192, 11), (512, 8160, 2),
                       (481, 8192, 2), (512, 6144, 0)]:
        if seed == 0:
            x = verify.make_input(k, h, 1, "rank-one", False)[0]
        else:
            rng = np.random.default_rng(20261228 + seed)
            v = rng.standard_normal(k, dtype=np.float32)
            if seed == 2:
                v[-1] = v[0] = 0
                signs = (-1) ** (np.arange(h) % 4)
            else:
                signs = rng.choice([1., -1.], h)
            x = v[:, None] * signs.astype(np.float32)
        yield f"rank-one-{seed}", x
        yield f"rank-one-{seed}", x.T.copy()

    # A second strong column and rectangular padding. A correction which
    # assumes the entire weak subspace is the complement of one vector fails.
    rng = np.random.default_rng(9103)
    x = rng.standard_normal((257, 2), dtype=np.float32)
    signs = rng.choice([1., -1.], 4099).astype(np.float32)
    a = x[:, np.arange(4099) % 2] * signs
    yield "rank-two", a
    yield "rank-two", a.T.copy()

    # A nonzero direction below the weak threshold must keep its sigma.
    a = np.zeros((4097, 193), np.float32)
    np.fill_diagonal(a, np.geomspace(1., 2.**-25, 193))
    yield "tiny-tail", a
    yield "tiny-tail", a.T.copy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    exe = args.binary.resolve(strict=True)
    config = SimpleNamespace(device=args.device, repeat=2, warmup=0, full_large=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with verify.Jobs(exe) as jobs, args.output.open("w", encoding="utf-8") as out:
        for name, a in cases():
            m, n = a.shape
            data = np.ascontiguousarray(a)[None]
            with tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp).resolve()
                data.tofile(folder / "A_batch.bin")

                def run(ref=None, side=None):
                    return verify.solve(config, "gesvdj", exe, folder, data, name,
                                        ref, "candidate", jobs, side)

                s, full = run()
                if name == "tiny-tail":
                    np.testing.assert_allclose(s[0, -1], 2.**-25, rtol=1e-4, atol=0.)
                side = "left" if m > n else "right"
                record = dict(m=m, n=n, input=name, full=full,
                              long_only=run(s, side)[1], values=run(s)[1])
                print(json.dumps(record, allow_nan=False), file=out, flush=True)
                print("PASS", m, n, name, full["errors"], flush=True)


if __name__ == "__main__":
    main()
