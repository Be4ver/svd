"""Summarize saved device regression CSVs without rerunning the operator."""
import argparse
import csv
import json
from pathlib import Path


def summary(rows):
    columns = ["residual", "spectrum", "u_orthogonality", "vh_orthogonality",
               "right_triplet", "left_triplet", "kernel_ms", "sweeps"]
    if not rows:
        return {"cases": 0}
    return {"cases": len(rows), "maxima": {
        key: {"value": max(float(r[key]) for r in rows),
              "case": {k: v for k, v in max(rows, key=lambda r: float(r[key])).items()
                       if k in ["m", "n", "kind", "cores", "refresh", "seed"]}}
        for key in columns}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=Path("summary.json"))
    args = parser.parse_args()
    rows = []
    sources = []
    for path in args.csv:
        current = list(csv.DictReader(path.open()))
        rows += current
        sources.append({"file": path.name, "cases": len(current)})
    result = {"sources": sources, "all": summary(rows),
              "normal_range": summary([r for r in rows if r["kind"] != "subnormal"]),
              "subnormal": summary([r for r in rows if r["kind"] == "subnormal"])}
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
