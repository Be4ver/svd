"""Check adaptive complex SVD decisions, independent overrides and numerical outputs."""
import argparse
import json
from pathlib import Path

import numpy as np

from check_device import check, matrix


def sample_reference(a):
    """Compute the 16-column statistic in complex128, excluding zero-norm pairs."""
    m, n = a.shape
    k = min(m, n)
    ix = (2 * np.arange(16) + 1) * k // 32
    x = (a if m >= n else a.conj().T)[:, ix].astype(np.complex128)
    norms = np.linalg.norm(x, axis=0)
    small = np.count_nonzero(norms <= norms.max() * 2.0**-10)
    live = norms > 0
    x = x[:, live] / norms[live]
    cosine = np.abs(x.conj().T @ x)[np.triu_indices(x.shape[1], 1)]
    return small, cosine.max(initial=0), k * np.mean(cosine**2) if cosine.size else 0.0


def make_input(m, n, kind):
    if kind == "dependent":
        a = matrix(m, n, "random", 971)
        # The correlation is almost entirely imaginary. Keep the input full rank.
        a[:, 48] = 1j * a[:, 16] + 0.02 * a[:, 48]
    elif kind == "orthogonal":
        a = matrix(m, n, "identity", 971)
        a[16, 48] = 1e-6j
    elif kind == "graded":
        a = matrix(m, n, "identity", 971)
        a[:, :128] *= 2.0**-11  # Four small samples, one of them exactly zero.
        a[:, 16] = 0
        a[144, 176] = 0.1j
    else:
        a = matrix(m, n, kind, 971)
    return a


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("--device", type=int, default=1)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run without -O to enable numerical checks")
    rows = []
    adaptive = ["--plan", "adaptive"]
    structured = "structured-fp32"
    # Expected reason, FP16 cap, QR steps and effective product. A missing
    # reason denotes an inactive plan, including the 512 rectangular boundary.
    cases = [
        (512, 512, "random", adaptive + ["--basis-product", "fp32"], "general", 1, 1, "fp32"),
        (512, 512, "dependent", adaptive, "graded-or-dependent", 0, 2, "fp32"),
        (512, 512, "orthogonal", adaptive, "nearly-orthogonal", 0, 1, "fp32"),
        (512, 512, "graded", adaptive, "graded-or-dependent", 0, 2, "fp32"),
        (512, 512, "condition10000", adaptive + ["--basis-product", structured],
         "concentrated", 0, 2, structured),
        (513, 577, "random", adaptive + ["--basis-product", structured], "general", 1, 1, "fp32"),
        (1024, 1024, "random", adaptive + ["--fp16-sweeps", "0"], "general", 0, 1, structured),
        (1025, 1024, "random", adaptive + ["--basis-steps", "2"], "general", 2, 2, structured),
        (1024, 1024, "random", adaptive, "general", 2, 1, structured),
        (512, 512, "orthogonal", adaptive + ["--fp16-sweeps", "3"], "nearly-orthogonal", 3, 1, "fp32"),
        (512, 512, "random", adaptive + ["--basis-steps", "2"], "general", 1, 2, "fp32"),
        (512, 513, "random", adaptive + ["--fp16-sweeps", "auto"], None, 0, 0, "none"),
        (512, 512, "random", ["--plan", "legacy"], None, 0, 0, "none"),
    ]
    for m, n, kind, options, reason, cap, steps, product in cases:
        a = make_input(m, n, kind)
        result = check(args.executable.resolve(), args.device, a, repeat=2, options=options)
        assert result["plan"] == ("legacy" if "legacy" in options else "adaptive"), result
        assert result["adaptive_active"] == (reason is not None), result
        assert (result["fp16_cap"], result["basis_steps"], result["basis_product"]) == (cap, steps, product), result
        assert result["structured_gram_steps"] == (steps - int(cap > 0) if product == structured else 0)
        if reason is not None:
            assert result["plan_reason"] == reason, result
            small, cosine, score = sample_reference(a)
            assert result["sample_small"] == small, result
            np.testing.assert_allclose([result["sample_max_cos"], result["fp16_score"]],
                                       [cosine, score], rtol=1e-5, atol=1e-13, err_msg=kind)
        assert len(result["runs"]) == 2, result
        for run in result["runs"]:
            assert run["converged"] and int(cap > 0) <= run["fp16_sweeps"] <= cap, run
            if "--fp16-sweeps" in options:
                assert run["fp16_sweeps"] == cap, run
            assert (run["probe_ms"] > 0) == result["adaptive_active"], run
        rows.append(dict(m=m, n=n, kind=kind, options=options, **result))
        print(json.dumps(rows[-1]), flush=True)
    if args.output:
        args.output.write_text(json.dumps(rows, indent=2))
    print(f"PASS {len(rows)} adaptive numerical cases")


if __name__ == "__main__":
    main()
