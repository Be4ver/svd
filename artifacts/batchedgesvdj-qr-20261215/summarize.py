"""Audit the 8/16/24/32 paired NPU retest and export the 240 updated square rows."""

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PREVIOUS = ROOT / "artifacts/batchedgesvdj-square-20261213"
SOURCE = PREVIOUS / "svd_cases_filled_optimized.csv"


def verify_record(r):
    assert len(r["samples"]) == 10 and all(math.isfinite(t) and t > 0 for t in r["samples"])
    assert min(r["samples"]) == r["ms"] and r["ratio"] == r["gpu"] / r["ms"]
    assert r["converged"] and r["completed_matrices"] == r["b"] and not r["max_remaining_rotations"]
    square = r["n"] in (24, 32) or (r["version"] == "final" and r["n"] == 16)
    path = ("square_aiv", 0) if square else ("resident_order8_16_24_32", 20)
    assert (r["schedule"], r["launch_aic"]) == path and r["launch_aiv"] == 40
    if square:
        assert r["phase_cycles"]["aiv_empty_queue"]["max"] == 0
    errors = r["errors"]
    assert len(errors) == (6 if r["withU"] else 3)
    assert errors["sigma"] < 5e-5 and all(0 <= v < 2e-4 for v in errors.values())


def read_pairs():
    history = {
        r["case"]: r for r in map(json.loads, (PREVIOUS / "paired.jsonl").read_text().splitlines())
    }
    # The previous square benchmark has historical inputs for 24 and 32. The 8/16
    # cases were generated separately before the paired replay.
    history.update(
        {
            r["case"]: r
            for r in map(json.loads, (HERE / "smallcheck.jsonl").read_text().splitlines())
        }
    )
    data = {}
    for line in (HERE / "paired.jsonl").read_text().splitlines():
        r = json.loads(line)
        key = (r["case"], r["withU"], r["version"])
        assert key not in data, key
        verify_record(r)
        assert r["version"] in ("base", "final") and r["n"] in (8, 16, 24, 32)
        assert r["input_sha256"] == history[r["case"]]["input_sha256"]
        data[key] = r
    assert set(data) == {
        (i, u, v) for i in range(2112, 2352) for u in (True, False) for v in ("base", "final")
    }
    return data


def audit_paco(data):
    paco = {}
    for line in (HERE / "paco.jsonl").read_text().splitlines():
        item = json.loads(line)
        key = (item["case"], item["version"])
        assert key not in paco
        paco[key] = item
        assert item["input_sha256"] == data[item["case"], True, "final"]["input_sha256"]
        assert item["reconstruction"] < 2e-4
        assert len(item["metrics"]["runs"]) == 13
        timed = item["metrics"]["runs"][3:]
        assert all(run["stage3_converged"] for run in timed)
        best = min(timed, key=lambda run: run["total_stream_ms"])
        assert item["total_ms"] == best["total_stream_ms"]
        assert item["seed_ms"] == best["stage1_seed_ms"]
        assert item["refine_ms"] == best["stage3_fp32_ms"]
        assert item["refine_sweeps"] == best["stage3_sweeps"]
    cases = range(2112, 2352, 15)
    variants = ("plain", "fp32-iter", "half", "mixed")
    assert set(paco) == {(i, v) for i in cases for v in variants}
    summary = {
        v: {
            k: statistics.mean(paco[i, v][k] for i in cases)
            for k in ("seed_ms", "refine_sweeps", "refine_ms", "total_ms")
        }
        for v in variants
    }
    summary["mixed_slower_than_plain"] = sum(
        paco[i, "mixed"]["total_ms"] > paco[i, "plain"]["total_ms"] for i in cases
    )
    return summary


def audit_tail(data):
    rows = json.loads((HERE / "tail_check.json").read_text())
    assert sorted(r["n"] for r in rows) == [8, 16, 24, 32]
    for r in rows:
        worst = max(
            (
                item
                for (case, q, version), item in data.items()
                if q and version == "final" and item["kappa"] == 10**8 and item["n"] == r["n"]
            ),
            key=lambda item: item["smin_rel_max"],
        )
        assert (r["case"], r["batch"]) == (worst["case"], worst["b"])
        assert 0 <= r["matrix_index"] < r["batch"]
        assert math.isclose(r["batched_rel"], worst["smin_rel_max"])
        ref = r["ref_min"]
        assert ref > 0 and math.isclose(r["actual_cond"], r["ref_max"] / ref)
        assert math.isclose(r["batched_rel"], abs(r["batched_min"] - ref) / ref)
        for version, digits in (("no_refresh", 0), ("mixed", 7)):
            result = r[version]
            assert result["converged"] and result["digits"] == digits
            assert result["reconstruction"] < 2e-4
            assert math.isclose(result["rel"], abs(result["sigma_min"] - ref) / ref)
            assert len(result["times_ms"]) == 10
            assert all(math.isfinite(t) and t > 0 for t in result["times_ms"])
    return len(rows)


def audit_repeats(data):
    seen = set()
    slow = []
    outliers = []
    for line in (HERE / "stability.jsonl").read_text().splitlines():
        record = json.loads(line)
        key = (record["case"], record["withU"], record["rep"])
        assert key not in seen
        seen.add(key)
        reference = data[record["case"], record["withU"], "final"]
        assert record["sha256"] == reference["output_sha256"]
        assert record["gpu"] == reference["gpu"]
        times = record["samples"]
        assert len(times) == 10 and all(t > 0 and math.isfinite(t) for t in times)
        outliers.extend((*key, t) for t in times if t >= record["gpu"])
        if statistics.median(times) >= record["gpu"]:
            slow.append(key)
    assert seen == {
        (i, u, j)
        for i in (
            2118,
            2179,
            2193,
            2223,
            2225,
            2237,
            2241,
            2292,
            2296,
            2298,
            2301,
            2302,
            2303,
            2346,
        )
        for u in (True, False)
        for j in range(5)
    }
    return {"verified_groups": len(seen), "median_misses": slow, "single_event_misses": outliers}


def audit_ablation(data):
    variants = {}
    for line in (HERE / "ablation.jsonl").read_text().splitlines():
        r = json.loads(line)
        key = r["case"], r["withU"]
        ref = data[key[0], key[1], "final"]
        assert r["version"] in ("noqr", "dense", "final")
        assert r["version"] not in variants.setdefault(key, {})
        verify_record(dict(r, version="final"))
        assert r["input_sha256"] == ref["input_sha256"] and r["gpu"] == ref["gpu"]
        assert r["n"] == ref["n"] and r["b"] == ref["b"]
        if r["version"] == "final":
            assert r["output_sha256"] == ref["output_sha256"]
        variants[key][r["version"]] = r
    expected = {
        (i, u)
        for (i, u, v), r in data.items()
        if v == "final" and r["n"] >= 16 and r["b"] in (1, 64, 512, 1024, 2048)
    }
    assert set(variants) == expected and len(expected) == 120

    def stats(rows):
        result = {"modes": len(rows)}
        for name in ("noqr", "dense"):
            gains = [r[name]["ms"] / r["final"]["ms"] for r in rows]
            result[name + "_over_final"] = statistics.geometric_mean(gains)
            result[name + "_slower"] = sum(g > 1 for g in gains)
        for name in ("noqr", "dense", "final"):
            result[name + "_mean_sweeps"] = sum(r[name]["total_sweeps"] for r in rows) / sum(
                r[name]["b"] for r in rows
            )
        return result

    summary = {"all": stats(list(variants.values()))}
    for n in (16, 24, 32):
        summary[n] = stats([v for v in variants.values() if v["final"]["n"] == n])
    return summary


def audit_auxiliary(data):
    def read(name):
        return json.loads((HERE / (name + ".json")).read_text())

    aux = {}
    for name, expected in (("regfinal", 144), ("edges", 29), ("high", 8), ("structured", 12)):
        runs = read(name)
        assert len(runs) == expected and all(r["converged"] for r in runs)
        assert all(max(r["errors"].values()) < 2e-4 for r in runs)
        aux[name] = len(runs)
    caps = read("sweep_check")
    assert len(caps) == 66 and all(1 <= r["sweeps"] <= r["cap"] for r in caps)
    assert all(r["converged"] == (r["max_remaining_rotations"] == 0) for r in caps)
    assert all(r["sweeps"] == r["cap"] or r["converged"] for r in caps)
    aux["capped_runs"] = len(caps)
    aux["cap_reached_before_convergence"] = sum(not r["converged"] for r in caps)
    with (HERE / "panel_check.csv").open(newline="") as f:
        panels = list(csv.DictReader(f))
    assert len(panels) == 128
    for row in panels:
        for variant in ("sparse", "dense"):
            times = json.loads(row[variant + "_samples"])
            assert len(times) == 10 and min(times) == float(row[variant + "_min"])
        assert int(row["batch"]) == int(row["width"]) * 40
        assert float(row["dense_min"]) / float(row["sparse_min"]) == float(row["dense_over_sparse"])
    aux["panel_dense_over_sparse"] = {
        w: statistics.geometric_mean(
            float(r["dense_over_sparse"]) for r in panels if int(r["width"]) == w
        )
        for w in range(1, 17)
    }
    checksums = {}
    for name in ("standalone", "clean_build"):
        runs = read(name)
        assert len(runs) == 8
        seen = set()
        for record in runs:
            key = record["case"], record["withU"]
            assert key not in seen
            seen.add(key)
            ref = data[key[0], key[1], "final"]
            assert record["errors"] == ref["errors"] and record["gpu"] == ref["gpu"]
            metrics = record["metrics"]
            assert metrics["completed_matrices"] == ref["b"] and metrics["converged"]
            assert metrics["schedule"] == ref["schedule"] and metrics["compute_q"] == key[1]
            assert len(metrics["stream_ms"]) == 13
            assert record["ms"] == min(metrics["stream_ms"][3:])
            assert record["sha256"] == checksums.setdefault(key, record["sha256"])
            if "output_sha256" in ref:
                assert record["sha256"] == ref["output_sha256"]
        assert len(checksums) == 8
        aux[name + "_wins"] = sum(r["ms"] < r["gpu"] for r in runs)
    return aux


def audit_profile():
    # Order and repetition counts from profile.sh. Drop the first launch of each shape.
    cases = (2223, 2243, 2303, 2346)
    with (HERE / "op_summary.csv").open(encoding="utf-8-sig", newline="") as f:
        tasks = list(csv.DictReader(f))
    assert len(tasks) == 6 * len(cases)
    for row in tasks:
        assert row["Op Name"] == "batched_gesvdj_square" and int(row["Block Dim"]) == 40
        for unit in ("mac", "mte1", "mte2", "fixpipe"):
            assert float(row[f"aic_{unit}_time(us)"]) == 0
    columns = (
        "Task Duration(us)",
        "aiv_vec_time(us)",
        "aiv_scalar_time(us)",
        "aiv_mte2_time(us)",
        "aiv_mte3_time(us)",
        "Task Wait Time(us)",
    )
    return {
        case: {
            name: statistics.median(float(row[name]) for row in tasks[6 * i + 1 : 6 * i + 6])
            for name in columns
        }
        for i, case in enumerate(cases)
    }


def audit_new_inputs(data):
    groups = {}
    for line in (HERE / "new_seeds.jsonl").read_text().splitlines():
        r = json.loads(line)
        key = r["case"], r["withU"]
        ref = data[key[0], key[1], "final"]
        assert ref["input_sha256"] != r["input_sha256"]
        assert (r["n"], r["batch"], r["cond"]) == (ref["n"], ref["b"], ref["kappa"])
        assert r["historical_gpu_ms"] == ref["gpu"]
        for v in ("base", "final"):
            run = r[v]
            assert run["converged"] and 0 < run["mean_sweeps"] <= run["max_sweeps"] <= 200
            assert len(run["samples"]) == 10 and min(run["samples"]) == run["min_ms"] > 0
            assert statistics.median(run["samples"]) == run["median_ms"]
            assert max(run["errors"].values()) < 2e-4 and run["errors"]["sigma"] < 5e-5
        groups.setdefault(key, []).append(r)
    assert set(groups) == {(2237, False), (2292, True), (2301, True), (2302, True), (2303, True)}
    summary = {}
    for (case, q), rows in groups.items():
        assert len(rows) == len({r["input_sha256"] for r in rows}) == 20
        assert {r["seed"] for r in rows} == {case + k * 10000 for k in range(1, 21)}
        historical = rows[0]["historical_gpu_ms"]
        medians = [r["final"]["median_ms"] for r in rows]
        gains = [r["base"]["min_ms"] / r["final"]["min_ms"] for r in rows]
        summary[case] = dict(
            withU=q,
            inputs=len(rows),
            historical_gpu_ms=historical,
            min_below_history=sum(r["final"]["min_ms"] < historical for r in rows),
            median_below_history=sum(t < historical for t in medians),
            median_ms_range=[min(medians), max(medians)],
            faster_than_base=sum(g > 1 for g in gains),
            npu_gain=statistics.geometric_mean(gains),
            max_error=max(max(r["final"]["errors"].values()) for r in rows),
        )
    return summary


def summarize(rows):
    def gm(name):
        return statistics.geometric_mean(r[name] for r in rows)

    def per_matrix(name):
        return sum(r[name] * r["batch"] for r in rows) / sum(r["batch"] for r in rows)

    return dict(
        modes=len(rows),
        old_mean_sweeps=per_matrix("old_mean_sweeps"),
        new_mean_sweeps=per_matrix("new_mean_sweeps"),
        faster_median_vs_gpu=sum(r["new_median_ms"] < r["gpu_ms"] for r in rows),
        faster_than_old=sum(r["npu_gain"] > 1 for r in rows),
        original_faster_than_gpu=sum(r["gpu_over_csv"] > 1 for r in rows),
        retest_faster_than_gpu=sum(r["gpu_over_old"] > 1 for r in rows),
        faster_than_gpu=sum(r["gpu_over_new"] > 1 for r in rows),
        gpu_over_csv=gm("gpu_over_csv"),
        gpu_over_old=gm("gpu_over_old"),
        gpu_over_new=gm("gpu_over_new"),
        npu_gain=gm("npu_gain"),
        median_event_gain=gm("median_event_gain"),
        min_gain=min(r["npu_gain"] for r in rows),
        min_gpu_over_new=min(r["gpu_over_new"] for r in rows),
        min_gpu_over_median=min(r["gpu_ms"] / r["new_median_ms"] for r in rows),
        total_ms_old=sum(r["old_ms"] for r in rows),
        total_ms_new=sum(r["new_ms"] for r in rows),
    )


def write(name, rows):
    with (HERE / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--paired-only",
        action="store_true",
        help="Export benchmark CSVs without requiring validation and profiler logs.",
    )
    args = parser.parse_args()
    data = read_pairs()
    with SOURCE.open(newline="", encoding="utf-8-sig") as f:
        table = list(csv.DictReader(f))
    results = []
    for r in table:
        if r["m"] != r["n"] or r["n"] not in ("8", "16", "24", "32"):
            continue
        case = int(r["case_id"])
        for q, mode in [(True, "withU"), (False, "noU")]:
            old, new = (data[case, q, version] for version in ("base", "final"))
            gpu = float(r["time_" + mode + "_ms"])
            for item in (old, new):
                assert (item["n"], item["b"], item["kappa"], item["gpu"]) == (
                    int(r["n"]),
                    int(r["batch"]),
                    int(r["cond"]),
                    gpu,
                )
            timing = "npu_batchedgesvdj_" + mode + "_ms"
            ratio = "speedup_batchedgesvdj_" + mode
            entry = dict(
                case_id=case,
                n=new["n"],
                batch=new["b"],
                cond=new["kappa"],
                mode=mode,
                gpu_ms=gpu,
                csv_ms=float(r[timing]),
                old_ms=old["ms"],
                new_ms=new["ms"],
                gpu_over_csv=float(r[ratio]),
                gpu_over_old=old["ratio"],
                gpu_over_new=new["ratio"],
                npu_gain=old["ms"] / new["ms"],
                median_event_gain=statistics.median(old["samples"])
                / statistics.median(new["samples"]),
                old_sweeps=old["sweeps"],
                new_sweeps=new["sweeps"],
                old_mean_sweeps=old["total_sweeps"] / old["b"],
                new_mean_sweeps=new["total_sweeps"] / new["b"],
                old_median_ms=statistics.median(old["samples"]),
                new_median_ms=statistics.median(new["samples"]),
                base_smin_rel_p50=old["smin_rel_p50"],
                final_smin_rel_p50=new["smin_rel_p50"],
                base_smin_rel_max=old["smin_rel_max"],
                final_smin_rel_max=new["smin_rel_max"],
                **new["errors"],
            )
            results.append(entry)
            r[timing], r[ratio] = format(new["ms"], ".9g"), format(new["ratio"], ".9g")
    assert len(results) == 480
    for row in table:
        case = int(row["case_id"])
        if (case, True, "final") in data:
            for version in ("base", "final"):
                for key in ("input_sha256", "b", "n", "kappa"):
                    assert data[case, True, version][key] == data[case, False, version][key]
    summary = {}
    for n in (8, 16, 24, 32):
        for q in ("withU", "noU"):
            group = [r for r in results if r["n"] == n and r["mode"] == q]
            assert len(group) == 60
            summary[f"{n}_{q}"] = summarize(group)
    summary["overall"] = summarize(results)
    summary["optimized_orders"] = summarize([r for r in results if r["n"] >= 16])
    summary["orders_24_32"] = summarize([r for r in results if r["n"] >= 24])
    summary["by_order"] = {
        n: summarize([r for r in results if r["n"] == n]) for n in (8, 16, 24, 32)
    }
    if not args.paired_only:
        summary["paco"] = audit_paco(data)
        summary["spectrum_stress_cases"] = audit_tail(data)
        summary["stability"] = audit_repeats(data)
        summary["ablation"] = audit_ablation(data)
        summary["validation"] = audit_auxiliary(data)
        summary["profile_medians"] = audit_profile()
        summary["new_seeds"] = audit_new_inputs(data)
    summary["single_event_misses"] = [
        (case, q, t)
        for (case, q, version), item in data.items()
        if version == "final"
        for t in item["samples"]
        if t >= item["gpu"]
    ]
    summary["by_cond"] = {
        k: summarize([r for r in results if r["cond"] == k])
        for k in sorted({r["cond"] for r in results})
    }
    summary["by_order_cond"] = {
        f"{n}_{k}": summarize([r for r in results if (r["n"], r["cond"]) == (n, k)])
        for n, k in sorted({(r["n"], r["cond"]) for r in results})
    }
    summary["misses"] = [
        (r["case_id"], r["mode"], r["gpu_over_new"]) for r in results if r["gpu_over_new"] <= 1
    ]
    summary["matrices_checked"] = sum(r["batch"] for r in results)
    summary["max_errors"] = {
        k: max(r.get(k, 0) for r in results)
        for k in ("sigma", "b_orth", "vt_orth", "q_orth", "q_a", "reconstruction")
    }
    summary["smallest_singular_value_kappa_1e8_withU"] = {}
    for n in (8, 16, 24, 32):
        group = [r for r in results if r["n"] == n and r["cond"] == 10**8 and r["mode"] == "withU"]
        assert len(group) == 15
        summary["smallest_singular_value_kappa_1e8_withU"][n] = {
            key: agg(r[key] for r in group)
            for version in ("base", "final")
            for key, agg in (
                (version + "_smin_rel_p50", statistics.median),
                (version + "_smin_rel_max", max),
            )
        }
    write("comparison.csv", results)
    write("svd_cases_filled_optimized.csv", table)
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
