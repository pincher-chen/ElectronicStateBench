#!/usr/bin/env python3
"""Evaluate DeepH-E3 HDF5 block predictions against converged targets."""

from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np


def load_ids(path: Path) -> list[str]:
    ids: list[str] = []
    seen: set[str] = set()
    for line in path.read_text().splitlines():
        material_id = line.strip()
        if material_id and material_id not in seen:
            seen.add(material_id)
            ids.append(material_id)
    if not ids:
        raise ValueError(f"No structure IDs found in {path}")
    return ids


def sample_error(prediction_path: Path, target_path: Path) -> dict[str, float | int]:
    with h5py.File(prediction_path, "r") as prediction, h5py.File(target_path, "r") as target:
        prediction_keys = set(prediction.keys())
        target_keys = set(target.keys())
        common_keys = prediction_keys & target_keys
        extra_keys = prediction_keys - target_keys

        absolute_sum = 0.0
        element_count = 0
        for key in common_keys:
            predicted_block = np.asarray(prediction[key], dtype=np.float64)
            target_block = np.asarray(target[key], dtype=np.float64)
            if predicted_block.shape != target_block.shape:
                raise ValueError(
                    f"Block {key} has prediction shape {predicted_block.shape} "
                    f"but target shape {target_block.shape}"
                )
            absolute_sum += float(np.abs(predicted_block - target_block).sum())
            element_count += int(target_block.size)

    if extra_keys:
        raise ValueError(
            f"Prediction contains {len(extra_keys)} blocks absent from the target; "
            f"first_extra={next(iter(extra_keys), None)}"
        )
    if element_count == 0:
        raise ValueError("No matrix elements were evaluated")
    return {
        "blocks": len(common_keys),
        "target_blocks": len(target_keys),
        "block_coverage": len(common_keys) / len(target_keys),
        "elements": element_count,
        "absolute_sum": absolute_sum,
        "mae": absolute_sum / element_count,
    }


def evaluate_material(task: tuple[str, Path, Path, str, str]) -> dict[str, object]:
    material_id, prediction_root, target_root, prediction_name, target_name = task
    metrics = sample_error(
        prediction_root / material_id / prediction_name,
        target_root / material_id / target_name,
    )
    return {"material_id": material_id, **metrics}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids-file", required=True, type=Path)
    parser.add_argument("--prediction-root", required=True, type=Path)
    parser.add_argument("--target-root", required=True, type=Path)
    parser.add_argument("--prediction-name", default="hamiltonians_pred.h5")
    parser.add_argument("--target-name", default="hamiltonians.h5")
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--progress-every", type=int, default=100)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    ids = load_ids(args.ids_file)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    total_absolute_sum = 0.0
    total_elements = 0
    total_blocks = 0

    tasks = [
        (
            material_id,
            args.prediction_root,
            args.target_root,
            args.prediction_name,
            args.target_name,
        )
        for material_id in ids
    ]
    if args.workers > 1:
        executor = ProcessPoolExecutor(max_workers=args.workers)
        results = executor.map(evaluate_material, tasks)
    else:
        executor = None
        results = map(evaluate_material, tasks)

    for index, row in enumerate(results, start=1):
        rows.append(row)
        metrics = row
        total_absolute_sum += float(metrics["absolute_sum"])
        total_elements += int(metrics["elements"])
        total_blocks += int(metrics["blocks"])
        if args.progress_every > 0 and (index % args.progress_every == 0 or index == len(ids)):
            print(
                f"samples={index}/{len(ids)} "
                f"weighted_mae={total_absolute_sum / total_elements:.12g}",
                flush=True,
            )
    if executor is not None:
        executor.shutdown()

    with (args.out_dir / "per_sample_mae.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "material_id",
                "blocks",
                "target_blocks",
                "block_coverage",
                "elements",
                "absolute_sum",
                "mae",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    sample_maes = np.asarray([float(row["mae"]) for row in rows], dtype=np.float64)
    summary = {
        "ids_file": str(args.ids_file),
        "prediction_root": str(args.prediction_root),
        "target_root": str(args.target_root),
        "prediction_name": args.prediction_name,
        "target_name": args.target_name,
        "samples": len(rows),
        "total_blocks": total_blocks,
        "total_target_blocks": sum(int(row["target_blocks"]) for row in rows),
        "block_coverage": total_blocks / sum(int(row["target_blocks"]) for row in rows),
        "total_elements": total_elements,
        "absolute_sum": total_absolute_sum,
        "weighted_mae": total_absolute_sum / total_elements,
        "macro_mae": float(sample_maes.mean()),
        "median_mae": float(np.median(sample_maes)),
    }
    (args.out_dir / "metrics_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
