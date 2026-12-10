"""Audit the refreshed CSV and publish all 240 before/after comparisons."""
from collections import defaultdict
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from benchmark_batchedgesvdj_csv import is_supported_case, NPU_COLUMNS

p = argparse.ArgumentParser()
p.add_argument('--candidate-sha256', required=True)
p.add_argument('--refresh-input', type=Path,
               help='Preserved CSV actually uploaded for this refresh')
args = p.parse_args()
assert len(args.candidate_sha256) == 64


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        return reader.fieldnames, list(reader)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


before_path, after_path = OUT / "svd_cases_before.csv", ROOT / "svd_cases_filled.csv"
headers_before, before = read_csv(before_path)
headers_after, after = read_csv(after_path)
assert headers_before == headers_after
assert len(before) == len(after)
for old, new in zip(before, after):
    assert {k: v for k, v in old.items() if k not in NPU_COLUMNS} == {
        k: v for k, v in new.items() if k not in NPU_COLUMNS
    }, old["case_id"]
    if not is_supported_case(new):
        assert all(new[k] == old[k] for k in NPU_COLUMNS), old["case_id"]

reports = sorted(ROOT.glob("artifacts/batchedgesvdj-perf-*/benchmark_report.json"), key=lambda p: p.stat().st_mtime)
source_sha = sha(before_path)
intermediate_source_sha = "c83d6a2d803d5f8ab0c894629e033424adb5af933e78ff329526880732ced14e"
allowed_sources = {source_sha, intermediate_source_sha}
if args.refresh_input:
    allowed_sources.add(sha(args.refresh_input))
matches = []
for path in reports:
    report = json.loads(path.read_text(encoding="utf-8"))
    if (report.get("source_csv_sha256") in allowed_sources and
            report.get("updated_csv_sha256") == sha(after_path) and
            report.get("candidate_sha256") == args.candidate_sha256):
        matches.append((path, report))
assert matches, "No benchmark report matches the before/after CSV hashes"
report_path, report = matches[-1]
assert report["candidate_sha256"] == args.candidate_sha256
measurements = {r["case_id"]: r for r in report["results"]}
assert len(measurements) == report["eligible_rows"] == 240
detail = []
for old, new in zip(before, after):
    if not is_supported_case(new):
        continue
    measured = measurements[new["case_id"]]
    row = {k: new[k] for k in ("case_id", "m", "n", "batch", "cond", "seed")}
    row["input_sha256"] = measured["input_sha256"]
    for mode in ("withU", "noU"):
        assert measured["status"][mode] == "measured", measured
        assert measured[f"{mode}_converged"] is True
        assert measured[f"{mode}_completed_matrices"] == int(new["batch"])
        samples = measured[f"{mode}_samples_ms"]
        assert len(samples) == 10 and all(math.isfinite(x) and x > 0 for x in samples)
        col = f"npu_batchedgesvdj_{mode}_ms"
        old_ms, new_ms, gpu_ms = float(old[col]), float(new[col]), float(new[f"time_{mode}_ms"])
        assert old_ms > 0 and new_ms > 0
        assert math.isclose(new_ms, min(samples), rel_tol=1e-8)
        assert math.isclose(float(new[f"speedup_batchedgesvdj_{mode}"]), gpu_ms / new_ms, rel_tol=1e-8)
        row.update({
            f"{mode}_gpu_ms": gpu_ms,
            f"{mode}_before_ms": old_ms,
            f"{mode}_after_ms": new_ms,
            f"{mode}_before_over_after": old_ms / new_ms,
            f"{mode}_time_change_percent": (new_ms / old_ms - 1) * 100,
            f"{mode}_gpu_over_after": gpu_ms / new_ms,
            f"{mode}_max_sweeps": measured[f"{mode}_sweeps"],
        })
    detail.append(row)
detail.sort(key=lambda r: (int(r["m"]), int(r["n"]), int(r["batch"]), float(r["cond"])))
assert len(detail) == 240
write_csv(OUT / "csv-before-after.csv", detail)

groups = defaultdict(list)
for row in detail:
    groups[("all", "all")].append(row)
    groups[("shape", f"{row['m']}x{row['n']}")].append(row)
    groups[("batch", str(row["batch"]))].append(row)
    groups[("cond", str(row["cond"]))].append(row)
summary = []
for (dimension, group), rows in groups.items():
    item = {"dimension": dimension, "group": group, "cases": len(rows)}
    for mode in ("withU", "noU"):
        ratios = [r[f"{mode}_before_over_after"] for r in rows]
        item.update({
            f"{mode}_geomean_before_over_after": statistics.geometric_mean(ratios),
            f"{mode}_faster_cases": sum(r > 1 for r in ratios),
            f"{mode}_geomean_gpu_over_after": statistics.geometric_mean(r[f"{mode}_gpu_over_after"] for r in rows),
            f"{mode}_faster_than_gpu_cases": sum(r[f"{mode}_gpu_over_after"] > 1 for r in rows),
            f"{mode}_min_before_over_after": min(ratios),
            f"{mode}_max_before_over_after": max(ratios),
        })
    summary.append(item)
write_csv(OUT / "csv-group-summary.csv", summary)

# Compare separately with the immutable executable's freshly measured step-0 baseline.
_, baseline = read_csv(OUT / "baseline-table.csv")
by_id = {r["case_id"]: r for r in detail}
baseline_detail = []
for old in baseline:
    row = by_id[old["case_id"]]
    assert old["input_sha256"] == row["input_sha256"], old["case_id"]
    mode = old["mode"]
    old_ms, new_ms = float(old["ms"]), row[f"{mode}_after_ms"]
    baseline_detail.append({
        "case_id": old["case_id"], "m": row["m"], "n": row["n"],
        "batch": row["batch"], "cond": row["cond"], "mode": mode,
        "input_sha256": row["input_sha256"], "step0_ms": old_ms,
        "final_ms": new_ms, "step0_over_final": old_ms / new_ms,
        "step0_avg_sweeps": old["average_sweeps"],
        "step0_max_sweeps": old["max_sweeps"],
        "final_max_sweeps": row[f"{mode}_max_sweeps"],
    })
write_csv(OUT / "step0-vs-final.csv", baseline_detail)

lines = [
    "# BatchedGesvdj：240 组 CSV 更新前后对比", "",
    f"源 CSV：`svd_cases_before.csv`；更新 CSV：`../../svd_cases_filled.csv`。报告：`{report_path.relative_to(ROOT).as_posix()}`。",
    "生产程序 SHA256：`" + report["candidate_sha256"] + "`。device 0；每模式 3 次预热后取 10 次 event 时间的最小值。", "",
    "`前/后` > 1 表示本次更快；单位 ms。更新前列取自已有 CSV，代表上次测量，不是本轮任务 0 基线。",
    "本轮冻结基线的同输入比较另见 `step0-vs-final.csv`。输入按 shape、batch、cond、seed 再生；已核对与本轮任务 0 输入的 SHA256，未证明与原 GPU 输入逐字节相同。",
    "这是跨运行的时间比较，包含运行间噪声；优化是否保留以各任务的同二进制配对消融为依据。", "",
    "## 分组汇总", "",
    "| 分组维度 | 值 | 组数 | withU 前/后几何均值 | noU 前/后几何均值 | withU 更快组数 | noU 更快组数 | withU GPU/新NPU | noU GPU/新NPU |",
    "|---|---|---:|---:|---:|---:|---:|---:|---:|",
]
for row in summary:
    lines.append(f"| {row['dimension']} | {row['group']} | {row['cases']} | {row['withU_geomean_before_over_after']:.4f} | {row['noU_geomean_before_over_after']:.4f} | {row['withU_faster_cases']} | {row['noU_faster_cases']} | {row['withU_geomean_gpu_over_after']:.4f} | {row['noU_geomean_gpu_over_after']:.4f} |")
lines += ["", "## 全部 240 组（按 shape、batch、cond 排序）", "",
    "| case | shape | batch | cond | withU 旧ms | withU 新ms | 前/后 | GPU/新NPU | noU 旧ms | noU 新ms | 前/后 | GPU/新NPU |",
    "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
]
for row in detail:
    lines.append(f"| {row['case_id']} | {row['m']}x{row['n']} | {row['batch']} | {float(row['cond']):.0e} | {row['withU_before_ms']:.6f} | {row['withU_after_ms']:.6f} | {row['withU_before_over_after']:.3f} | {row['withU_gpu_over_after']:.3f} | {row['noU_before_ms']:.6f} | {row['noU_after_ms']:.6f} | {row['noU_before_over_after']:.3f} | {row['noU_gpu_over_after']:.3f} |")
(OUT / "csv-before-after.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
audit = {"eligible_cases": len(detail), "modes": 2 * len(detail), "rows": len(after),
    "source_cells_preserved": True, "unsupported_cells_preserved": True,
    "all_modes_converged": True, "all_timing_samples_complete": True,
    "report": report_path.relative_to(ROOT).as_posix(), "before_sha256": sha(before_path),
    "after_sha256": sha(after_path), "summary": summary, "step0_matched_modes": len(baseline_detail),
    "candidate_sha256": args.candidate_sha256, "report_sha256": sha(report_path),
    "refresh_input_sha256": report['source_csv_sha256']}
(OUT / "csv-audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
print(json.dumps({k: v for k, v in audit.items() if k != "summary"}, indent=2))
print(json.dumps(summary[:5], indent=2))
