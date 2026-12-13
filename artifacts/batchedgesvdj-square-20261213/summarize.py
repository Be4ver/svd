"""Audit the paired ACL events and export the original CSV with only 24/32 rows updated."""
import csv
import json
import math
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HISTORY = ROOT / "artifacts/batchedgesvdj-perf-20261210_202714_5d74ce/benchmark_report.json"
SOURCE = ROOT / "svd_cases_filled.csv"


def read_pairs():
    history = {int(r["case_id"]): r for r in json.loads(HISTORY.read_text())["results"]}
    data = {}
    for line in (HERE / "paired.jsonl").read_text().splitlines():
        r = json.loads(line)
        key = (r["case"], r["withU"], r["version"])
        assert key not in data, key
        assert len(r["samples"]) == 10 and all(math.isfinite(t) and t > 0 for t in r["samples"])
        assert min(r["samples"]) == r["ms"] and r["ratio"] == r["gpu"] / r["ms"]
        assert r["input_sha256"] == history[r["case"]]["input_sha256"]
        assert r["converged"] and r["completed_matrices"] == r["b"] and not r["max_remaining_rotations"]
        if r["version"] == "final":
            assert (r["schedule"], r["launch_aic"], r["launch_aiv"]) == ("square_aiv", 0, 40)
            errors = r["errors"]
            assert len(errors) == (6 if r["withU"] else 3)
            assert errors["sigma"] < 5e-5 and all(0 <= v < 2e-4 for v in errors.values())
        data[key] = r
    assert len(data) == 480
    return data


def summarize(rows):
    def gm(name):
        return statistics.geometric_mean(r[name] for r in rows)

    return dict(modes=len(rows), faster_than_old=sum(r["npu_gain"] > 1 for r in rows),
                original_faster_than_gpu=sum(r["gpu_over_csv"] > 1 for r in rows),
                retest_faster_than_gpu=sum(r["gpu_over_old"] > 1 for r in rows),
                faster_than_gpu=sum(r["gpu_over_new"] > 1 for r in rows),
                gpu_over_csv=gm("gpu_over_csv"), gpu_over_old=gm("gpu_over_old"),
                gpu_over_new=gm("gpu_over_new"), npu_gain=gm("npu_gain"),
                median_event_gain=gm("median_event_gain"),
                min_gain=min(r["npu_gain"] for r in rows),
                total_ms_old=sum(r["old_ms"] for r in rows), total_ms_new=sum(r["new_ms"] for r in rows))


def check_routes(data):
    by_case = {}
    for line in (HERE / "route.jsonl").read_text().splitlines():
        r = json.loads(line)
        key = r["case"], r["withU"]
        assert r["input_sha256"] == data[r["case"], r["withU"], "old"]["input_sha256"]
        assert r["n"] == 32 and r["converged"] and r["completed_matrices"] == r["b"]
        assert min(r["samples"]) == r["ms"] and r["ms"] > 0
        timings = by_case.setdefault(key, {})
        assert r["version"] not in timings
        timings[r["version"]] = r["ms"]
    assert len(by_case) == 16
    ratios = [t["old:--order32-route:queue"] / t["old"] for t in by_case.values()]
    return dict(pairs=len(ratios), queue_faster=sum(r < 1 for r in ratios),
                queue_over_direct=statistics.geometric_mean(ratios), min_ratio=min(ratios))


def write(name, rows):
    with (HERE / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    data = read_pairs()
    with SOURCE.open(newline="", encoding="utf-8-sig") as f:
        table = list(csv.DictReader(f))
    results = []
    for r in table:
        if r["m"] != r["n"] or r["n"] not in ("24", "32"):
            continue
        case = int(r["case_id"])
        for q, mode in [(True, "withU"), (False, "noU")]:
            old, new = (data[case, q, version] for version in ("old", "final"))
            gpu = float(r["time_" + mode + "_ms"])
            for item in (old, new):
                assert (item["n"], item["b"], item["kappa"], item["gpu"]) == (
                    int(r["n"]), int(r["batch"]), int(r["cond"]), gpu)
            timing = "npu_batchedgesvdj_" + mode + "_ms"
            ratio = "speedup_batchedgesvdj_" + mode
            entry = dict(case_id=case, n=new["n"], batch=new["b"], cond=new["kappa"],
                         mode=mode, gpu_ms=gpu, csv_ms=float(r[timing]), old_ms=old["ms"],
                         new_ms=new["ms"], gpu_over_csv=float(r[ratio]), gpu_over_old=old["ratio"],
                         gpu_over_new=new["ratio"], npu_gain=old["ms"] / new["ms"],
                         median_event_gain=statistics.median(old["samples"]) / statistics.median(new["samples"]),
                         old_sweeps=old["sweeps"], new_sweeps=new["sweeps"], **new["errors"])
            results.append(entry)
            r[timing], r[ratio] = format(new["ms"], ".9g"), format(new["ratio"], ".9g")
    assert len(results) == 240
    write("comparison.csv", results)
    write("svd_cases_filled_optimized.csv", table)
    summary = {}
    for n in (24, 32):
        for q in ("withU", "noU"):
            group = [r for r in results if r["n"] == n and r["mode"] == q]
            assert len(group) == 60
            summary[f"{n}_{q}"] = summarize(group)
    summary["overall"] = summarize(results)
    summary["order32_routes"] = check_routes(data)
    summary["matrices_checked"] = sum(r["batch"] for r in results)
    summary["max_errors"] = {k: max(r.get(k, 0) for r in results) for k in
                             ("sigma", "b_orth", "vt_orth", "q_orth", "q_a", "reconstruction")}
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
