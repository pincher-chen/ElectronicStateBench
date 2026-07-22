#!/usr/bin/env python3
"""Build enriched ELECTRAFI manifests and DDP-balanced pilot sample lists."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import median


def to_int(row: dict[str, str], key: str) -> int:
    return int(float(row[key]))


def to_float(row: dict[str, str], key: str) -> float:
    text = row.get(key, "")
    return float(text) if text else 0.0


def quantile(values: list[int], q: float) -> int:
    if not values:
        return 0
    if len(values) == 1:
        return values[0]
    pos = q * (len(values) - 1)
    low = int(pos)
    high = min(low + 1, len(values) - 1)
    frac = pos - low
    return int(round(values[low] * (1.0 - frac) + values[high] * frac))


def load_rows(manifest: Path) -> list[dict[str, str]]:
    with manifest.open(newline="") as handle:
        rows = list(csv.DictReader(handle))

    enriched: list[dict[str, str]] = []
    for row in rows:
        output = Path(row["output"])
        status = row.get("status", "")
        if status != "ok" or not output.exists():
            row["usable"] = "0"
            row["file_size_bytes"] = "0"
        else:
            row["usable"] = "1"
            row["file_size_bytes"] = str(output.stat().st_size)
        nx, ny, nz = to_int(row, "nx"), to_int(row, "ny"), to_int(row, "nz")
        natoms = to_int(row, "natoms")
        grid_points = nx * ny * nz
        row["grid_points"] = str(grid_points)
        row["cost_score"] = str(grid_points * max(natoms, 1))
        row["grid_shape"] = f"{nx}x{ny}x{nz}"
        row["header_charge_per_atom"] = f"{to_float(row, 'header_charge') / max(natoms, 1):.8g}"
        enriched.append(row)
    return enriched


def write_manifest(rows: list[dict[str, str]], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def balanced_order(rows: list[dict[str, str]], ranks: int) -> list[dict[str, str]]:
    bins: list[list[dict[str, str]]] = [[] for _ in range(ranks)]
    loads = [0 for _ in range(ranks)]
    for row in sorted(rows, key=lambda item: int(item["cost_score"]), reverse=True):
        rank = min(range(ranks), key=lambda idx: (loads[idx], idx))
        bins[rank].append(row)
        loads[rank] += int(row["cost_score"])

    ordered: list[dict[str, str]] = []
    max_len = max(len(items) for items in bins) if bins else 0
    for i in range(max_len):
        for rank in range(ranks):
            if i < len(bins[rank]):
                ordered.append(bins[rank][i])
    for row in ordered:
        row["split_rank_hint"] = str(ordered.index(row) % ranks)
    return ordered


def select_rows(rows: list[dict[str, str]], count: int, max_grid_points: int | None) -> list[dict[str, str]]:
    usable = [row for row in rows if row["usable"] == "1"]
    if max_grid_points is not None:
        usable = [row for row in usable if int(row["grid_points"]) <= max_grid_points]
    usable = sorted(usable, key=lambda item: (int(item["grid_points"]), int(item["cost_score"]), item["material_id"]))
    if len(usable) < count:
        raise ValueError(f"need {count} usable rows, got {len(usable)}")
    return usable[:count]


def write_list(rows: list[dict[str, str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(row["output"] for row in rows) + "\n")


def summarize(rows: list[dict[str, str]], split_rows: dict[str, list[dict[str, str]]]) -> dict[str, object]:
    usable = [row for row in rows if row["usable"] == "1"]
    grid_values = sorted(int(row["grid_points"]) for row in usable)
    cost_values = sorted(int(row["cost_score"]) for row in usable)
    summary: dict[str, object] = {
        "total_rows": len(rows),
        "usable_rows": len(usable),
        "grid_points": {
            "min": grid_values[0] if grid_values else 0,
            "p50": int(median(grid_values)) if grid_values else 0,
            "p75": quantile(grid_values, 0.75),
            "p90": quantile(grid_values, 0.90),
            "p95": quantile(grid_values, 0.95),
            "max": grid_values[-1] if grid_values else 0,
        },
        "cost_score": {
            "min": cost_values[0] if cost_values else 0,
            "p50": int(median(cost_values)) if cost_values else 0,
            "p90": quantile(cost_values, 0.90),
            "max": cost_values[-1] if cost_values else 0,
        },
        "largest_samples": [
            {
                "material_id": row["material_id"],
                "formula": row.get("formula", ""),
                "grid_shape": row["grid_shape"],
                "grid_points": int(row["grid_points"]),
                "natoms": int(row["natoms"]),
                "output": row["output"],
            }
            for row in sorted(usable, key=lambda item: int(item["grid_points"]), reverse=True)[:20]
        ],
        "splits": {},
    }
    for name, selected in split_rows.items():
        loads: dict[str, int] = {}
        counts: dict[str, int] = {}
        for idx, row in enumerate(selected):
            rank = str(idx % 2)
            loads[rank] = loads.get(rank, 0) + int(row["cost_score"])
            counts[rank] = counts.get(rank, 0) + 1
        summary["splits"][name] = {
            "count": len(selected),
            "grid_points_max": max(int(row["grid_points"]) for row in selected),
            "grid_points_median": int(median([int(row["grid_points"]) for row in selected])),
            "rank_cost_loads": loads,
            "rank_counts": counts,
            "rank_cost_imbalance": max(loads.values()) / max(min(loads.values()), 1) if loads else 0,
        }
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-manifest", required=True)
    parser.add_argument("--list-dir", required=True)
    parser.add_argument("--prefix", default="electrafi_hcd_pilot_balanced")
    parser.add_argument("--sizes", default="8,32,128")
    parser.add_argument("--ranks", type=int, default=2)
    parser.add_argument("--max-grid-points", type=int, default=0)
    parser.add_argument("--summary-json", required=True)
    args = parser.parse_args()

    rows = load_rows(Path(args.manifest))
    write_manifest(rows, Path(args.output_manifest))

    max_grid_points = args.max_grid_points or None
    split_rows: dict[str, list[dict[str, str]]] = {}
    list_dir = Path(args.list_dir)
    for size in [int(item) for item in args.sizes.split(",") if item.strip()]:
        selected = select_rows(rows, size, max_grid_points)
        ordered = balanced_order(selected, args.ranks)
        name = f"{args.prefix}{size}"
        split_rows[name] = ordered
        write_list(ordered, list_dir / f"{name}.txt")

    summary = summarize(rows, split_rows)
    summary_path = Path(args.summary_json)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary["splits"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
