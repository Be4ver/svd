#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Benchmark Ascend BatchedGesvdj for cases in svd_cases_filled.csv.

This command runs locally and dispatches the measured workload to ``server``.
The remote worker generates each supported input with gen_matrix_batch.py,
runs BatchedGesvdj with and without U, and returns an atomically updated CSV.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from typing import Iterable, Mapping


NPU_COLUMNS = (
    "npu_batchedgesvdj_withU_ms",
    "speedup_batchedgesvdj_withU",
    "npu_batchedgesvdj_noU_ms",
    "speedup_batchedgesvdj_noU",
)
SUPPORTED_MAX_ORDER = 32
DEFAULT_CANDIDATE = "/home/zhushengrui/project/BatchedGesvdj/build/batched_gesvdj_main"
ASCEND_ENV = "/usr/local/Ascend/ascend-toolkit/set_env.sh"
DRIVER_LIBS = (
    "/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/common:"
    "/usr/local/Ascend/driver/lib64/driver"
)


def is_supported_case(row: Mapping[str, str]) -> bool:
    """Return whether the current BatchedGesvdj CLI accepts this CSV row."""
    try:
        m, n = int(row["m"]), int(row["n"])
        batch = int(row["batch"])
        cond = float(row["cond"])
    except (KeyError, TypeError, ValueError):
        return False
    return (
        1 <= m <= SUPPORTED_MAX_ORDER
        and 1 <= n <= SUPPORTED_MAX_ORDER
        and batch > 0
        and math.isfinite(cond)
        and cond >= 1.0
        and row.get("dtype", "").strip().lower() == "float32"
    )


def speedup(gpu_ms: object, npu_ms: object) -> float | None:
    """Calculate GPU time / NPU time when both are positive finite values."""
    try:
        gpu, npu = float(gpu_ms), float(npu_ms)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(gpu) or not math.isfinite(npu) or gpu <= 0 or npu <= 0:
        return None
    return gpu / npu


def extract_npu_time(
    metrics: Mapping[str, object], batch: int, warmups: int, repeats: int
) -> float | None:
    """Use the minimum post-warmup event time only for a complete converged run."""
    if metrics.get("converged") is not True:
        return None
    if metrics.get("completed_matrices") != batch:
        return None
    samples = metrics.get("stream_ms")
    if not isinstance(samples, list) or len(samples) != warmups + repeats:
        return None
    try:
        measured = [float(value) for value in samples[warmups:]]
    except (TypeError, ValueError):
        return None
    if len(measured) != repeats or any(not math.isfinite(v) or v <= 0 for v in measured):
        return None
    return min(measured)


def _format_number(value: object) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return ""
    return format(number, ".9g") if math.isfinite(number) else ""


def apply_measurements(
    rows: list[dict[str, str]], measurements: Mapping[str, Mapping[str, object]]
) -> tuple[list[str], list[dict[str, str]]]:
    """Append/update four NPU columns and preserve every other source cell."""
    headers = list(rows[0]) if rows else []
    if not headers:
        raise ValueError("CSV has no data rows")
    missing_source = {"case_id", "m", "n", "batch", "cond", "dtype",
                      "time_withU_ms", "time_noU_ms"} - set(headers)
    if missing_source:
        raise ValueError(f"CSV is missing required columns: {sorted(missing_source)}")
    headers.extend(name for name in NPU_COLUMNS if name not in headers)
    eligible_ids = set()
    for row in rows:
        if not is_supported_case(row):
            continue
        case_id = row.get("case_id", "").strip()
        if not case_id or case_id in eligible_ids:
            raise ValueError(f"Missing or duplicate supported case_id: {case_id!r}")
        eligible_ids.add(case_id)
        if case_id not in measurements:
            raise ValueError(f"No benchmark result for supported case_id={case_id}")

    if set(measurements) != eligible_ids:
        extra = set(measurements) - eligible_ids
        raise ValueError(f"Benchmark result case IDs do not match supported CSV rows: {sorted(extra)}")

    updated = []
    for original in rows:
        row = dict(original)
        for name in NPU_COLUMNS:
            row[name] = ""
        if is_supported_case(row):
            result = measurements[row["case_id"].strip()]
            with_u = result.get("withU_ms")
            no_u = result.get("noU_ms")
            row[NPU_COLUMNS[0]] = _format_number(with_u)
            row[NPU_COLUMNS[1]] = _format_number(speedup(row["time_withU_ms"], with_u))
            row[NPU_COLUMNS[2]] = _format_number(no_u)
            row[NPU_COLUMNS[3]] = _format_number(speedup(row["time_noU_ms"], no_u))
        updated.append(row)
    return headers, updated


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames:
            raise ValueError(f"CSV has no header: {path}")
        return list(reader.fieldnames), [dict(row) for row in reader]


def _write_csv_atomic(path: Path, headers: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=headers, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _safe_case_name(case_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", case_id)[:80] or "case"


def mode_order(case_id: str) -> tuple[bool, bool]:
    """Return a deterministic, balanced U/no-U order for any case identifier."""
    first_byte = int(hashlib.sha256(str(case_id).encode("utf-8")).hexdigest()[:2], 16)
    return (True, False) if first_byte % 2 == 0 else (False, True)


def _run_checked(command: list[str], *, env=None, timeout=None, log_path: Path | None = None) -> subprocess.CompletedProcess:
    completed = subprocess.run(command, capture_output=True, text=True, env=env, timeout=timeout)
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(completed.stdout + completed.stderr, encoding="utf-8")
    if completed.returncode:
        tail = (completed.stdout + completed.stderr)[-4000:]
        raise RuntimeError(f"Command failed ({completed.returncode}): {command!r}\n{tail}")
    return completed


def _measure_mode(
    candidate: Path,
    input_dir: Path,
    output_dir: Path,
    m: int,
    n: int,
    batch: int,
    device: int,
    max_sweeps: int,
    warmups: int,
    repeats: int,
    with_u: bool,
    log_path: Path,
) -> tuple[float | None, dict[str, object]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    command = [
        str(candidate), str(m), str(n), str(batch),
        "--device", str(device), "--block", "16",
        "--max-sweeps", str(max_sweeps), "--tol", "1.1920929e-7",
        "--repeat", str(warmups + repeats), "--sort",
        "--input-dir", str(input_dir), "--output-dir", str(output_dir),
    ]
    if with_u:
        command.append("--compute-u")
    try:
        _run_checked(command, timeout=1800, log_path=log_path)
        metrics_path = output_dir / "metrics.json"
        if not metrics_path.is_file():
            raise RuntimeError(f"Missing metrics file: {metrics_path}")
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        return extract_npu_time(metrics, batch, warmups, repeats), metrics
    finally:
        shutil.rmtree(output_dir, ignore_errors=True)


def _measure_case(
    row: Mapping[str, str],
    generator: Path,
    candidate: Path,
    work_dir: Path,
    device: int,
    max_sweeps: int,
    warmups: int,
    repeats: int,
    generator_dtype: str,
) -> dict[str, object]:
    case_id = row["case_id"].strip()
    m, n, batch = int(row["m"]), int(row["n"]), int(row["batch"])
    case_dir = work_dir / "cases" / _safe_case_name(case_id)
    input_dir = case_dir / "input"
    data_dir = case_dir / "generated"
    input_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    npy_path = data_dir / "A.npy"
    generator_command = [
        sys.executable, str(generator), "--m", str(m), "--n", str(n),
        "--batch", str(batch), "--cond", format(float(row["cond"]), ".17g"),
        "--seed", str(int(row["seed"])), "--dtype", generator_dtype,
        "--accum", "auto", "--out", str(npy_path), "--quiet",
    ]
    gen_log = case_dir / "generator.log"
    _run_checked(generator_command, timeout=3600, log_path=gen_log)

    import numpy as np

    matrices = np.load(npy_path, mmap_mode="r", allow_pickle=False)
    if matrices.shape != (batch, m, n):
        raise RuntimeError(f"Generator returned {matrices.shape}, expected {(batch, m, n)}")
    if matrices.dtype != np.dtype(generator_dtype):
        raise RuntimeError(f"Generator returned dtype {matrices.dtype}, expected {generator_dtype}")
    if generator_dtype != "float32":
        matrices = matrices.astype(np.float32)
    matrices.tofile(input_dir / "A_batch.bin")
    input_hash = _sha256(input_dir / "A_batch.bin")

    # Alternate the mode order by case to reduce systematic thermal/order bias.
    modes = mode_order(case_id)
    mode_results: dict[str, object] = {}
    status: dict[str, str] = {}
    for with_u in modes:
        label = "withU" if with_u else "noU"
        output_dir = case_dir / label
        try:
            npu_ms, metrics = _measure_mode(
                candidate, input_dir, output_dir, m, n, batch, device,
                max_sweeps, warmups, repeats, with_u,
                case_dir / f"{label}.log",
            )
            mode_results[f"{label}_ms"] = npu_ms
            status[label] = "measured" if npu_ms is not None else (
                "not_converged" if metrics.get("converged") is not True else "incomplete"
            )
            mode_results[f"{label}_sweeps"] = metrics.get("sweeps")
            mode_results[f"{label}_completed_matrices"] = metrics.get("completed_matrices")
            mode_results[f"{label}_converged"] = metrics.get("converged")
            mode_results[f"{label}_samples_ms"] = metrics.get("stream_ms", [])[warmups:]
        except Exception as exc:  # preserve other cases/mode results; missing time stays blank
            mode_results[f"{label}_ms"] = None
            status[label] = "error"
            mode_results[f"{label}_error"] = str(exc)
    shutil.rmtree(data_dir, ignore_errors=True)
    shutil.rmtree(input_dir, ignore_errors=True)
    return {
        "case_id": case_id,
        "m": m,
        "n": n,
        "batch": batch,
        "cond": float(row["cond"]),
        "seed": int(row["seed"]),
        "dtype": generator_dtype,
        "input_sha256": input_hash,
        "status": status,
        **mode_results,
    }


def _run_worker(args: argparse.Namespace) -> int:
    csv_path = Path(args.csv).resolve()
    generator = Path(args.generator).resolve()
    candidate = Path(args.candidate).resolve()
    work_dir = Path(args.work_dir).resolve()
    if not csv_path.is_file() or not generator.is_file() or not candidate.is_file():
        raise FileNotFoundError(f"Missing CSV, generator, or candidate: {csv_path}, {generator}, {candidate}")
    if args.warmups < 0 or args.repeats < 1 or args.max_sweeps < 1:
        raise ValueError("warmups must be >=0, repeats and max-sweeps must be positive")

    headers, rows = _read_csv(csv_path)
    eligible = [row for row in rows if is_supported_case(row)]
    measurements: dict[str, dict[str, object]] = {}
    report_path = work_dir / "benchmark_report.json"
    report: dict[str, object] = {
        "source_csv_sha256": _sha256(csv_path),
        "candidate": str(candidate),
        "candidate_sha256": _sha256(candidate),
        "generator": str(generator),
        "device": args.device,
        "warmups": args.warmups,
        "repeats": args.repeats,
        "timing_rule": f"minimum of {args.repeats} event samples after {args.warmups} warmups",
        "speedup_rule": "existing GPU time_withU_ms or time_noU_ms divided by matching NPU time",
        "input_rule": "gen_matrix_batch.py regenerates FP32 matrices from each CSV row's m, n, batch, cond, and seed; inputs are metadata-matched, not guaranteed byte-identical to the GPU run",
        "float32_condition_note": "For cond=1e8 the generator warns that FP32 quantization can move the realized condition number; timing comparison still uses the requested CSV condition and seed.",
        "unsupported_rows": len(rows) - len(eligible),
        "eligible_rows": len(eligible),
        "results": [],
    }
    if report_path.exists():
        existing = json.loads(report_path.read_text(encoding="utf-8"))
        if (existing.get("source_csv_sha256") != report["source_csv_sha256"] or
                existing.get("candidate_sha256") != report["candidate_sha256"] or
                existing.get("eligible_rows") != report["eligible_rows"]):
            raise RuntimeError("Existing worker report does not match this CSV/candidate")
        report = existing
    else:
        _atomic_json(report_path, report)
    measurements = {r["case_id"]: r for r in report["results"]}
    for index, row in enumerate(eligible, 1):
        if row["case_id"] in measurements:
            continue
        print(f"[{index}/{len(eligible)}] case_id={row['case_id']} {row['m']}x{row['n']} batch={row['batch']} cond={row['cond']}", flush=True)
        measurement = _measure_case(
            row, generator, candidate, work_dir, args.device, args.max_sweeps,
            args.warmups, args.repeats, args.generator_dtype,
        )
        measurements[measurement["case_id"]] = measurement
        report["results"].append(measurement)
        _atomic_json(report_path, report)
        print(json.dumps(measurement, separators=(",", ":")), flush=True)

    updated_headers, updated_rows = apply_measurements(rows, measurements)
    if updated_headers[:len(headers)] != headers:
        raise RuntimeError("CSV header order changed unexpectedly")
    _write_csv_atomic(csv_path, updated_headers, updated_rows)
    report["updated_csv_sha256"] = _sha256(csv_path)
    _atomic_json(report_path, report)
    print(json.dumps({"completed": len(measurements), "csv": str(csv_path),
                      "report": str(report_path),
                      "withU_valid": sum(r.get("withU_ms") is not None for r in measurements.values()),
                      "noU_valid": sum(r.get("noU_ms") is not None for r in measurements.values())},
                     separators=(",", ":")), flush=True)
    return 0


def _ssh(host: str, command: str, timeout: int | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["ssh", "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=120", host, command],
        capture_output=True, text=True, timeout=timeout,
    )


def _ssh_stream(host: str, command: str) -> int:
    """Stream worker progress locally so a long benchmark remains observable."""
    process = subprocess.Popen(
        ["ssh", "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=120", host, command],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert process.stdout is not None
    for line in process.stdout:
        print(line, end="", flush=True)
    return process.wait()


def _run_local(args: argparse.Namespace) -> int:
    csv_path = Path(args.csv).resolve()
    generator = Path(args.generator).resolve()
    script = Path(__file__).resolve()
    if not csv_path.is_file() or not generator.is_file():
        raise FileNotFoundError(f"Missing CSV or generator: {csv_path}, {generator}")
    headers, rows = _read_csv(csv_path)
    eligible = [row for row in rows if is_supported_case(row)]
    if len(eligible) != 240:
        raise RuntimeError(f"Expected the 240 current supported cases, found {len(eligible)}")
    if args.dry_run:
        print(json.dumps({"csv": str(csv_path), "rows": len(rows),
                          "eligible": len(eligible), "unsupported": len(rows) - len(eligible),
                          "new_columns": NPU_COLUMNS}, indent=2))
        return 0

    initial_hash = _sha256(csv_path)

    remote_root = args.remote_root.rstrip("/")
    remote_dir = f"{remote_root}/bgesvdj_csv_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
    mkdir = _ssh(args.host, f"mkdir -p {shlex.quote(remote_dir)}", timeout=30)
    if mkdir.returncode:
        raise RuntimeError(f"Cannot create remote work directory: {mkdir.stderr.strip()}")
    for source, destination in (
        (csv_path, f"{remote_dir}/svd_cases_filled.csv"),
        (generator, f"{remote_dir}/gen_matrix_batch.py"),
        (script, f"{remote_dir}/benchmark_batchedgesvdj_csv.py"),
    ):
        copy = subprocess.run(["scp", str(source), f"{args.host}:{destination}"],
                              capture_output=True, text=True, timeout=120)
        if copy.returncode:
            raise RuntimeError(f"SCP failed for {source}: {copy.stderr.strip()}")

    quote = shlex.quote
    worker_cmd = (
        f"source {quote(ASCEND_ENV)} && "
        f"export LD_LIBRARY_PATH={quote(DRIVER_LIBS)}:$LD_LIBRARY_PATH && "
        f"cd {quote(remote_dir)} && "
        f"python3 benchmark_batchedgesvdj_csv.py --worker "
        f"--csv svd_cases_filled.csv --generator gen_matrix_batch.py "
        f"--candidate {quote(args.candidate)} --device {args.device} "
        f"--work-dir {quote(remote_dir + '/run')} --warmups {args.warmups} "
        f"--repeats {args.repeats} --max-sweeps {args.max_sweeps} "
        f"--generator-dtype {args.generator_dtype}"
    )
    print(f"Running remote benchmark on {args.host}: {len(eligible)} supported cases, 2 modes each.", flush=True)
    run_code = _ssh_stream(args.host, worker_cmd)
    if run_code:
        raise RuntimeError(f"Remote benchmark failed with exit code {run_code}; work files remain at {remote_dir}")

    downloaded_csv = csv_path.with_name(csv_path.name + ".remote.tmp")
    report_dir = csv_path.parent / "artifacts" / (
        f"batchedgesvdj-perf-{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    )
    report_dir.mkdir(parents=True, exist_ok=True)
    report = report_dir / "benchmark_report.json"
    report_remote_tmp = report.with_suffix(".json.remote.tmp")
    for remote_source, local_destination in (
        (f"{args.host}:{remote_dir}/svd_cases_filled.csv", downloaded_csv),
        (f"{args.host}:{remote_dir}/run/benchmark_report.json", report_remote_tmp),
    ):
        copy = subprocess.run(["scp", remote_source, str(local_destination)],
                              capture_output=True, text=True, timeout=120)
        if copy.returncode:
            raise RuntimeError(f"SCP result failed for {remote_source}: {copy.stderr.strip()}")
    if _sha256(csv_path) != initial_hash:
        downloaded_csv.unlink(missing_ok=True)
        raise RuntimeError("Local source CSV changed during remote run; kept both versions without overwriting it")
    downloaded_headers, downloaded_rows = _read_csv(downloaded_csv)
    if len(downloaded_rows) != len(rows) or downloaded_headers[-4:] != list(NPU_COLUMNS):
        raise RuntimeError("Downloaded CSV failed row-count/header verification; original left untouched")
    os.replace(downloaded_csv, csv_path)
    os.replace(report_remote_tmp, report)
    print(f"Updated {csv_path}; remote logs and report remain at {remote_dir}", flush=True)
    return 0


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default=str(root / "svd_cases_filled.csv"))
    parser.add_argument("--generator", default=str(root / "gen_matrix_batch.py"))
    parser.add_argument("--host", default="server")
    parser.add_argument("--candidate", default=DEFAULT_CANDIDATE)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--remote-root", default="/dev/shm")
    parser.add_argument("--remote-timeout", type=int, default=86400)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--max-sweeps", type=int, default=200)
    parser.add_argument("--generator-dtype", choices=("float32",), default="float32")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--work-dir", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker and not args.work_dir:
        parser.error("--worker requires --work-dir")
    return args


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.worker:
        return _run_worker(args)
    return _run_local(args)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        raise SystemExit(1)
