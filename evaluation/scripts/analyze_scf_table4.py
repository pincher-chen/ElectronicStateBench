#!/usr/bin/env python3
"""Build paper Table 4 statistics from remote ABACUS SCF logs.

The iteration comparison is restricted to pairs for which both the learned
initializer and the cold SAD reference converged. SCF-loop speedup uses summed
per-iteration GE ``TIME/s`` values from ``running.log`` for those strict pairs.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from statistics import mean, median, quantiles


ITER_RE = re.compile(rb"#ELEC ITER#\s+(\d+)")
CONVERGED_RE = re.compile(
    rb"#SCF IS CONVERGED#|charge density convergence is achieved|convergence has been achieved",
    re.I,
)
TOTAL_TIME_RE = re.compile(rb"TOTAL\s+Time\s*:\s*([0-9]+(?:\.[0-9]+)?)", re.I)
MATERIAL_RE = re.compile(r"^(?:.+__)?(agm\d+)$")

DENSITY_CASES = {
    "charge3net_dcd",
    "charge3net_tcd",
    "edengnn_dcd",
    "electrafi_rho_direct",
    "oracle_density",
}
OUTPUT_OVERRIDES = {
    **{case: "OUT.Scf-Spinoff-H" for case in DENSITY_CASES},
    "hamgnn_dm_delta_updated": "OUT.Scf-Spinoff-H",
}


def parse_log(path: Path) -> dict[str, object]:
    if not path.is_file():
        return {"loops": None, "converged": False, "time_s": None}
    loops = None
    converged = False
    time_s = None
    # Some failed calculations produce very large logs. Stream lines so a
    # malformed sample cannot exhaust memory on the remote login node.
    with path.open("rb") as handle:
        for line in handle:
            if match := ITER_RE.search(line):
                loops = max(loops or 0, int(match.group(1)))
            if CONVERGED_RE.search(line):
                converged = True
            if match := TOTAL_TIME_RE.search(line):
                time_s = float(match.group(1))
    return {
        "loops": loops,
        "converged": converged,
        "time_s": time_s,
    }


@lru_cache(maxsize=None)
def parse_scf_loop_time(path: Path) -> float | None:
    if not path.is_file():
        return None
    value = 0.0
    found = False
    with path.open("rb") as handle:
        for line in handle:
            fields = line.split()
            if fields and re.fullmatch(rb"GE\d+", fields[0]):
                try:
                    value += float(fields[-1])
                    found = True
                except ValueError:
                    pass
    return value if found else None


def model_log(case: str, leaf: Path) -> Path:
    output = OUTPUT_OVERRIDES.get(case, f"OUT.SCFInit_{case}")
    return leaf / output / "running_scf.log"


def material_leaves(case_dir: Path) -> list[tuple[str, Path]]:
    result = []
    for path in case_dir.iterdir():
        if path.is_dir() and (match := MATERIAL_RE.match(path.name)):
            result.append((match.group(1), path))
    return sorted(result)


def iqr(values: list[int]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    if len(values) == 1:
        value = float(values[0])
        return value, value
    q1, _, q3 = quantiles(values, n=4, method="inclusive")
    return q1, q3


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = fraction * (len(ordered) - 1)
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    weight = index - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def summarize(case: str, rows: list[dict[str, object]]) -> dict[str, object]:
    successful = [r for r in rows if r["model_converged"] and r["model_loops"] is not None]
    paired = [
        r for r in rows
        if r["model_converged"] and r["reference_converged"]
        and r["model_loops"] is not None and r["reference_loops"] is not None
    ]
    deltas = [int(r["reference_loops"]) - int(r["model_loops"]) for r in paired]
    achieved_ratios = [
        int(r["model_loops"]) / int(r["reference_loops"])
        for r in paired if int(r["reference_loops"]) > 0
    ]
    q1, q3 = iqr(deltas)
    timed = [r for r in paired if r["model_time_s"] is not None and r["reference_time_s"] is not None]
    speedups = [float(r["reference_time_s"]) / float(r["model_time_s"]) for r in timed]
    return {
        "case": case,
        "n": len(rows),
        "converged": len(successful),
        "convergence_pct": 100.0 * len(successful) / len(rows),
        "median_iterations": median(int(r["model_loops"]) for r in successful) if successful else None,
        "paired_n": len(paired),
        "median_delta_iterations": median(deltas) if deltas else None,
        "delta_q1": q1,
        "delta_q3": q3,
        "faster": sum(value > 0 for value in deltas),
        "same": sum(value == 0 for value in deltas),
        "slower": sum(value < 0 for value in deltas),
        "faster_pct": 100.0 * sum(value > 0 for value in deltas) / len(deltas) if deltas else None,
        "same_pct": 100.0 * sum(value == 0 for value in deltas) / len(deltas) if deltas else None,
        "slower_pct": 100.0 * sum(value < 0 for value in deltas) / len(deltas) if deltas else None,
        "median_achieved_ratio": median(achieved_ratios) if achieved_ratios else None,
        "mean_achieved_ratio": mean(achieved_ratios) if achieved_ratios else None,
        "aggregate_achieved_ratio": (
            sum(int(r["model_loops"]) for r in paired)
            / sum(int(r["reference_loops"]) for r in paired)
            if paired and sum(int(r["reference_loops"]) for r in paired) > 0 else None
        ),
        "p95_achieved_ratio": percentile(achieved_ratios, 0.95),
        "max_achieved_ratio": max(achieved_ratios) if achieved_ratios else None,
        "timed_paired_n": len(timed),
        "median_time_speedup": median(speedups) if speedups else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark_root", type=Path)
    parser.add_argument("--reference-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--cases", nargs="*")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--details-csv",
        type=Path,
        help="Reuse an audited loop/convergence CSV and read only small root running.log files for timing.",
    )
    args = parser.parse_args()

    cases = args.cases or sorted(
        path.name for path in args.benchmark_root.iterdir()
        if path.is_dir() and material_leaves(path)
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict[str, object]] = []
    summaries: list[dict[str, object]] = []

    if args.details_csv:
        with args.details_csv.open(newline="") as handle:
            source_rows = [
                row for row in csv.DictReader(handle)
                if not args.cases or row["case"] in args.cases
            ]

        def add_time(row: dict[str, str]) -> dict[str, object]:
            if "model_log" not in row or "reference_log" not in row:
                model_time_s = float(row["model_time_s"]) if row.get("model_time_s") else None
                reference_time_s = (
                    float(row["reference_time_s"])
                    if row.get("reference_time_s") else None
                )
            elif row.get("model_time_s") and row.get("reference_time_s"):
                model_time_s = float(row["model_time_s"])
                reference_time_s = float(row["reference_time_s"])
            else:
                model_scf = Path(row["model_log"])
                reference_scf = Path(row["reference_log"])
                model_time_s = parse_scf_loop_time(model_scf.parents[1] / "running.log")
                reference_time_s = parse_scf_loop_time(
                    reference_scf.parents[1] / "running.log"
                )
            return {
                **row,
                "model_loops": int(row["model_loops"]) if row["model_loops"] else None,
                "reference_loops": int(row["reference_loops"]) if row["reference_loops"] else None,
                "model_converged": row["model_converged"] == "True",
                "reference_converged": row["reference_converged"] == "True",
                "model_time_s": model_time_s,
                "reference_time_s": reference_time_s,
            }

        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
            all_rows = list(executor.map(add_time, source_rows))
        grouped = {case: [] for case in cases}
        for row in all_rows:
            grouped.setdefault(str(row["case"]), []).append(row)
        summaries = [summarize(case, grouped[case]) for case in cases if grouped.get(case)]
        for summary in summaries:
            print(json.dumps(summary, sort_keys=True), flush=True)
    else:
        material_ids = sorted({
            material_id
            for case in cases
            for material_id, _leaf in material_leaves(args.benchmark_root / case)
        })
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
            reference_values = list(executor.map(
                lambda material_id: parse_log(
                    args.reference_root / material_id / "OUT.Scf-Spinoff-H" / "running_scf.log"
                ),
                material_ids,
            ))
        references = dict(zip(material_ids, reference_values))
        print(f"cached_references={len(references)}", flush=True)

        for case in cases:
            leaves = material_leaves(args.benchmark_root / case)

            def parse(item: tuple[str, Path]) -> dict[str, object]:
                material_id, leaf = item
                initialized_path = model_log(case, leaf)
                reference_path = args.reference_root / material_id / "OUT.Scf-Spinoff-H" / "running_scf.log"
                initialized = parse_log(initialized_path)
                reference = references[material_id]
                return {
                    "case": case,
                    "material_id": material_id,
                    "model_loops": initialized["loops"],
                    "reference_loops": reference["loops"],
                    "model_converged": initialized["converged"],
                    "reference_converged": reference["converged"],
                    "model_time_s": parse_scf_loop_time(leaf / "running.log"),
                    "reference_time_s": parse_scf_loop_time(
                        args.reference_root / material_id / "running.log"
                    ),
                    "model_log": str(initialized_path),
                    "reference_log": str(reference_path),
                }

            with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
                rows = list(executor.map(parse, leaves))
            all_rows.extend(rows)
            summary = summarize(case, rows)
            summaries.append(summary)
            print(json.dumps(summary, sort_keys=True), flush=True)

    detail_fields = list(all_rows[0]) if all_rows else ["case"]
    with (args.output_dir / "table4_details.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=detail_fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(all_rows)
    summary_fields = list(summaries[0]) if summaries else ["case"]
    with (args.output_dir / "table4_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(summaries)
    (args.output_dir / "table4_summary.json").write_text(
        json.dumps(summaries, indent=2, sort_keys=True) + "\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
