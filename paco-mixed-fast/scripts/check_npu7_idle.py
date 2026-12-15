#!/usr/bin/env python3
"""Fail-closed idle check for physical Ascend NPU 7."""
from dataclasses import dataclass
import json
import re
import subprocess
import sys
from typing import Optional, Tuple


@dataclass(frozen=True)
class NpuStatus:
    idle: bool
    aicore_percent: Optional[float]
    processes: Tuple[str, ...]
    hbm_used_mib: Optional[int]
    reason: str


def parse_npu_smi(text: str) -> NpuStatus:
    lines = text.splitlines()
    device_index = next((i for i, line in enumerate(lines)
                         if re.match(r"\s*\|\s*7\s+910B3\b", line)), None)
    if device_index is None or "OK" not in lines[device_index]:
        return NpuStatus(False, None, (), None, "physical NPU 7 missing or unhealthy")

    metrics = None
    for line in lines[device_index + 1:device_index + 5]:
        if "0000:" in line:
            fields = [field.strip() for field in line.split("|")[1:-1]]
            if len(fields) >= 3:
                values = re.findall(r"[0-9]+(?:\.[0-9]+)?", fields[-1])
                if len(values) >= 5:
                    metrics = (float(values[0]), int(float(values[-2])))
                    break
    if metrics is None:
        return NpuStatus(False, None, (), None, "NPU 7 telemetry row missing")

    try:
        aicore, hbm_used = metrics
    except (ValueError, IndexError, TypeError):
        return NpuStatus(False, None, (), None, "NPU 7 telemetry values unparseable")

    process_header = next((i for i, line in enumerate(lines)
                           if "Process id" in line and "Process name" in line), None)
    if process_header is None:
        return NpuStatus(False, aicore, (), hbm_used, "process table missing")

    no_process_marker = any("No running processes found in NPU 7" in line
                            for line in lines[process_header + 1:])
    process_rows = []
    for line in lines[process_header + 1:]:
        if "No running processes found" in line or line.lstrip().startswith("+"):
            continue
        # Chip and NPU share a column in npu-smi 25.5.1. Older exports
        # place them in separate columns or omit inner dividers entirely.
        fields = line.replace("|", " ").split()
        if fields and fields[0] == "7":
            process_rows.append(line.strip())

    if aicore != 0:
        reason = "NPU 7 AICore is active"
    elif process_rows:
        reason = "processes are listed on NPU 7"
    elif not no_process_marker:
        reason = "NPU 7 process status is ambiguous"
    else:
        reason = "NPU 7 idle"
    idle = aicore == 0 and not process_rows and no_process_marker
    return NpuStatus(idle, aicore, tuple(process_rows), hbm_used, reason)


def main() -> int:
    try:
        completed = subprocess.run(["npu-smi", "info"], check=True, text=True,
                                   capture_output=True)
    except (OSError, subprocess.CalledProcessError) as error:
        print(f"npu-smi failed: {error}", file=sys.stderr)
        return 2
    print(completed.stdout, end="")
    status = parse_npu_smi(completed.stdout)
    print(json.dumps({
        "physical_npu": 7,
        "idle": status.idle,
        "aicore_percent": status.aicore_percent,
        "processes": status.processes,
        "hbm_used_mib": status.hbm_used_mib,
        "reason": status.reason,
    }))
    if not status.idle:
        print(f"refusing device operation: {status.reason}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
