"""Summarize endpoint elapsed counters without adding concurrent endpoints."""
import argparse
import csv
import json
from pathlib import Path
import statistics


def summarize(path, timer_hz=50_000_000):
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    result = {}
    for engine in ["AIC", "AIV"]:
        selected = [row for row in rows if row["engine"] == engine]
        fields = {"wait_seconds": "wait_ticks"}
        if engine == "AIC":
            fields.update(gram_seconds="pair_mte_ticks",
                          apply_seconds="arithmetic_and_normalization_ticks",
                          basis_seconds="finalize_ticks",
                          compute_and_refresh_seconds="cube_ticks")
        else:
            fields["local_rotation_seconds"] = "pipeline_ticks"
        result[engine] = dict(endpoints=len(selected))
        for label, column in fields.items():
            values = [int(row[column]) / timer_hz for row in selected]
            result[engine][label] = dict(mean=statistics.mean(values), max=max(values))
    return dict(engines=result,
                scope="Blocked path only. Counters include transfers and local events. "
                      "AIC finalize_ticks records the QR basis stage in instrumented builds. "
                      "Concurrent endpoint times must not be added.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--timer-hz", type=int, default=50_000_000)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(summarize(args.trace, args.timer_hz), indent=2)
    if args.output:
        args.output.write_text(result)
    print(result)


if __name__ == "__main__":
    main()
