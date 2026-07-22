#!/usr/bin/env python3
"""Summarize paired ABACUS SCF logs for multiple initializer directories."""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
from pathlib import Path


GE_RE = re.compile(
    r"^\s*GE(?P<iteration>\d+)\s+(?P<energy>[-+0-9.eE]+)\s+"
    r"(?P<ediff>[-+0-9.eE]+)\s+(?P<drho>[-+0-9.eE]+)\s+(?P<seconds>[-+0-9.eE]+)"
)
TOTAL_RE = re.compile(r"^\s*TOTAL\s+Time\s*:\s*(?P<seconds>\d+)\s*$", re.MULTILINE)


def parse_method(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("method must be LABEL=ROOT")
    label, root = value.split("=", 1)
    return label, Path(root)


def parse_log(path: Path, threshold: float) -> dict[str, object]:
    if not path.is_file():
        return {"present": False, "converged": False, "iterations": "", "last_drho": "", "energy_ev": "", "wall_s": ""}
    text = path.read_text(errors="ignore")
    ge = [match for line in text.splitlines() if (match := GE_RE.match(line))]
    if not ge:
        return {"present": True, "converged": False, "iterations": 0, "last_drho": "", "energy_ev": "", "wall_s": ""}
    last = ge[-1]
    totals = TOTAL_RE.findall(text)
    last_drho = float(last.group("drho"))
    return {
        "present": True,
        "converged": last_drho < threshold and "FINISH Time" in text,
        "iterations": int(last.group("iteration")),
        "last_drho": last_drho,
        "energy_ev": float(last.group("energy")),
        "wall_s": int(totals[-1]) if totals else "",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids-file", type=Path, required=True)
    parser.add_argument("--method", action="append", type=parse_method, required=True)
    parser.add_argument("--baseline", default="cold")
    parser.add_argument("--threshold", type=float, default=1e-7)
    parser.add_argument("--out-csv", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    ids = [line.strip() for line in args.ids_file.read_text().splitlines() if line.strip()]
    methods = dict(args.method)
    if args.baseline not in methods:
        raise SystemExit(f"Missing baseline method: {args.baseline}")
    rows: list[dict[str, object]] = []
    for mid in ids:
        for label, root in methods.items():
            parsed = parse_log(root / mid / "running.log", args.threshold)
            rows.append({"material_id": mid, "method": label, **parsed})

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    by_key = {(str(row["material_id"]), str(row["method"])): row for row in rows}
    summary: dict[str, object] = {"baseline": args.baseline, "threshold": args.threshold, "samples": len(ids), "methods": {}}
    for label in methods:
        method_rows = [by_key[(mid, label)] for mid in ids]
        paired = []
        faster = equal = slower = 0
        for mid in ids:
            base = by_key[(mid, args.baseline)]
            value = by_key[(mid, label)]
            if not (base["converged"] and value["converged"]):
                continue
            delta = int(value["iterations"]) - int(base["iterations"])
            faster += delta < 0
            equal += delta == 0
            slower += delta > 0
            paired.append((base, value))
        converged = sum(bool(row["converged"]) for row in method_rows)
        iterations = [int(row["iterations"]) for row in method_rows if row["converged"]]
        wall = [int(row["wall_s"]) for row in method_rows if row["converged"] and row["wall_s"] != ""]
        iter_speedups = [int(base["iterations"]) / int(value["iterations"]) for base, value in paired]
        wall_speedups = [int(base["wall_s"]) / int(value["wall_s"]) for base, value in paired if base["wall_s"] != "" and value["wall_s"] != ""]
        summary["methods"][label] = {
            "converged": converged,
            "median_iterations": statistics.median(iterations) if iterations else None,
            "total_iterations_converged": sum(iterations),
            "median_wall_s": statistics.median(wall) if wall else None,
            "paired_converged": len(paired),
            "faster_equal_slower": [faster, equal, slower],
            "median_iteration_speedup": statistics.median(iter_speedups) if iter_speedups else None,
            "median_wall_speedup": statistics.median(wall_speedups) if wall_speedups else None,
        }
    args.out_json.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
