"""Validate the archived same-input runs and print a side-by-side timing CSV."""
import csv
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parent


def profile(path):
    with (path / "trace.csv").open(newline="") as stream:
        cores = [r for r in csv.DictReader(stream) if r["engine"] == "AIC"]
    assert len(cores) == 20
    fields = {"wait": "wait_ticks", "gram": "pair_mte_ticks",
              "apply": "arithmetic_and_normalization_ticks", "basis": "finalize_ticks"}
    return {f"{path.name}_mean_{name}_ms":
            round(statistics.mean(int(row[field]) for row in cores) / 50000, 3)
            for name, field in fields.items()}


def rows(size):
    cases = {}
    for group in ("base", "new"):
        folder = ROOT / f"{group}{size}"
        with (folder / "summary.csv").open(newline="") as file:
            for row in csv.DictReader(file):
                case, solver = row["case"], row["solver"]
                path = folder / case / solver
                metrics = json.loads((path / "metrics.json").read_text())
                quality = json.loads((path / "accuracy.json").read_text())
                assert row["input_sha256"] == json.loads((path / "input.json").read_text())["input_sha256"]
                assert quality["accuracy_pass"] and metrics["converged"]
                real = solver == "real"
                runs = metrics["runs"]
                assert len(runs) == 3 and all(
                    r["stage3_converged" if real else "converged"] for r in runs)
                samples = metrics["stream_ms"] if real else [r["kernel_ms"] for r in runs]
                assert statistics.median(samples) == float(row["median_ms"])
                if not real:
                    assert metrics["plan"] == "adaptive-v2"
                    assert abs(metrics["tolerance"] - 1e-6) < 1e-12
                if solver == "new":
                    assert metrics["large_pipeline"]
                    with (path / "sweeps.csv").open(newline="") as stream:
                        last = list(csv.DictReader(stream))[-1]
                    assert int(last["coarse"]) == int(last["active_pairs"]) == 0
                    assert int(last["rounds"]) == size // 32 - 1
                cases.setdefault(case, {})[solver] = row
    assert len(cases) == 3
    for case, records in cases.items():
        real, old, new = (records[s] for s in ("real", "v2", "new"))
        assert old["input_sha256"] == new["input_sha256"]
        if case.endswith("gaussian"):
            meta = json.loads((ROOT / f"base{size}" / case / "real" / "input.json").read_text())
            assert meta["source_sha256"] == new["input_sha256"]
        else:
            assert float(real["condition"]) == float(new["condition"])
        r, a, b = (float(x["median_ms"]) for x in (real, old, new))
        yield dict(case=case, paco_ms=r, old_ms=a, new_ms=b,
                   reduction_pct=round(100 * (1 - b / a), 3),
                   new_over_paco=round(b / r, 5), target_3_5=b <= 3.5 * r,
                   spectrum_relative=new["spectrum_relative"],
                   reconstruction_probe=new["reconstruction_probe"],
                   max_isometry_probe=max(float(new[k]) for k in
                                          ("u_isometry_probe", "vh_isometry_probe")),
                   max_triplet_probe=max(float(new[k]) for k in
                                         ("left_triplet_probe", "right_triplet_probe")),
                   **profile(ROOT / f"base{size}" / case / "v2"),
                   **profile(ROOT / f"new{size}" / case / "new"))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run without -O to enable checks")
    results = [*rows(4096), *rows(8192)]
    writer = csv.DictWriter(sys.stdout, fieldnames=list(results[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(results)
