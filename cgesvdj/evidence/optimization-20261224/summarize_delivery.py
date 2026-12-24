"""Rebuild the combined delivery summary from retained validation records."""
import csv
import json
from pathlib import Path
import sys


root = Path(__file__).resolve().parent / "delivery-validation"
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
from summarize_trace import summarize
from profile_op import validate

comparisons, records = [], []
stages = {}
for size in [64, 4096, 8192]:
    folder = root / f"compare-{size}"
    comparisons.extend(json.loads((folder / "summary.json").read_text()))
    records.extend(json.loads(line) for line in (folder / "records.jsonl").read_text().splitlines())
    if size > 64:
        for condition in [100, 10000]:
            trace = folder / f"{size}x{size}-cond{condition}" / "cgesvdj-0.trace.csv"
            stages[f"{size}-cond{condition}"] = summarize(trace)

formal = [r for r in records if r["sample"] >= 0]
assert len(formal) == 36 and len(records) == 40, "incomplete comparison records"
assert len(comparisons) == 6, "incomplete shape and condition coverage"
large_complex = [r for r in formal if r["solver"] == "cgesvdj" and r["size"] > 64]
accuracy_keys = ["spectrum_relative", "smallest_relative", "reconstruction_probe",
                 "adjoint_reconstruction_probe", "right_triplet_probe",
                 "left_triplet_probe", "u_isometry_probe", "vh_isometry_probe"]
target = [r for r in comparisons if r["case"].startswith("8192x8192")]
profiles = {}
for size in [4096, 8192]:
    folder = root / f"profile-{size}"
    saved = json.loads((folder / "summary.json").read_text())
    verified = validate((folder / "msprof.log").read_text(),
                        list((folder / "exports").glob("*-PipeUtilization.csv")),
                        saved["returncode"])
    assert verified["valid"] and verified["engines"] == saved["engines"]
    profiles[str(size)] = verified
configurations = [json.loads((root / f"compare-{size}" / "configuration.json").read_text())
                  for size in [64, 4096, 8192]]
complex_hashes = {c["complex_binary_sha256"] for c in configurations}
real_hashes = {c["real_binary_sha256"] for c in configurations}
assert len(complex_hashes) == len(real_hashes) == 1
summary = dict(
    formal_calls=len(formal), warmup_calls=len(records) - len(formal),
    all_accuracy_pass=all(r["accuracy_pass"] and r["converged"] for r in records),
    delivery_cases=len(json.loads((root / "delivery-smoke.json").read_text())),
    extended_cases=len(json.loads((root / "extended.json").read_text())),
    target_8192_observed_pass=len(target) == 2 and all(
        r["cgesvdj_passed"] and r["paco-mixed-only_passed"]
        and r["complex_over_real_time"] <= 4 for r in target),
    large_complex_accuracy_max={key: max(r[key] for r in large_complex) for key in accuracy_keys},
    comparisons=comparisons,
    verified_profiles=profiles,
    complex_binary_sha256=next(iter(complex_hashes)),
    real_binary_sha256=next(iter(real_hashes)),
    limitations=["Shared device and three formal samples per solver and case",
                 "Large cases use construction spectra and 16 Gaussian probes",
                 "Event times exclude host processing, copies and file I/O"],
)
(root / "validation-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
(root / "stage-summary.json").write_text(json.dumps(stages, indent=2) + "\n")
with (root / "comparison-all.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(comparisons[0]))
    writer.writeheader()
    writer.writerows(comparisons)
print(json.dumps(summary, indent=2))
