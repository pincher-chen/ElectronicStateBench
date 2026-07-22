#!/usr/bin/env python3
"""Compute full-grid charge NMAE from ABACUS restart files and converged states."""

from __future__ import annotations

import argparse
import csv
import json
import struct
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
POSTPROCESS = ROOT / "inference" / "scripts" / "postprocess"
if str(POSTPROCESS) not in sys.path:
    sys.path.insert(0, str(POSTPROCESS))


RESTART_NAME = "Scf-Spinoff-H-CHARGE-DENSITY.restart"


def cube_shape(path: Path) -> tuple[int, int, int]:
    lines = path.read_text(errors="replace").splitlines()
    natoms = abs(int(lines[2].split()[0]))
    return tuple(int(lines[3 + axis].split()[0]) for axis in range(3))


def restart_density(path: Path, shape: tuple[int, int, int]) -> np.ndarray:
    data = path.read_bytes()
    offset = 0

    def read_int() -> int:
        nonlocal offset
        value = struct.unpack_from("<i", data, offset)[0]
        offset += 4
        return int(value)

    def read_values(dtype: str, count: int) -> np.ndarray:
        nonlocal offset
        values = np.frombuffer(data, dtype=dtype, count=count, offset=offset).copy()
        offset += values.nbytes
        return values

    assert read_int() == 3
    _gamma_only, npwtot, nspin = read_int(), read_int(), read_int()
    assert read_int() == 3
    assert read_int() == 9
    read_values("<f8", 9)
    assert read_int() == 9
    assert read_int() == 3 * npwtot
    miller = read_values("<i4", 3 * npwtot).reshape(npwtot, 3)
    assert read_int() == 3 * npwtot
    assert nspin >= 1
    assert read_int() == npwtot
    rhog = read_values("<c16", npwtot)
    assert read_int() == npwtot
    grid = np.zeros(shape, dtype=np.complex128)
    grid[miller[:, 0] % shape[0], miller[:, 1] % shape[1], miller[:, 2] % shape[2]] = rhog
    return np.fft.ifftn(grid).real * int(np.prod(shape))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids-file", required=True, type=Path)
    parser.add_argument("--template-dir", required=True, type=Path)
    parser.add_argument("--reference-root", required=True, type=Path)
    parser.add_argument("--prediction-root", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()

    ids = [line.strip() for line in args.ids_file.read_text().splitlines() if line.strip()]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    total_abs = total_ref = 0.0
    for index, mid in enumerate(ids, start=1):
        shape = cube_shape(args.template_dir / f"{mid}.cube")
        reference = restart_density(args.reference_root / mid / "OUT.Scf-Spinoff-H" / RESTART_NAME, shape)
        prediction = restart_density(args.prediction_root / mid / "OUT.Scf-Spinoff" / RESTART_NAME, shape)
        abs_error = float(np.abs(prediction - reference).sum(dtype=np.float64))
        ref_l1 = float(np.abs(reference).sum(dtype=np.float64))
        total_abs += abs_error
        total_ref += ref_l1
        rows.append({"material_id": mid, "nmae": abs_error / ref_l1, "numel": reference.size})
        if index % 100 == 0 or index == len(ids):
            print(f"samples={index}/{len(ids)} global_nmae={total_abs / total_ref:.12g}", flush=True)

    with (args.out_dir / "per_sample_nmae.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["material_id", "nmae", "numel"])
        writer.writeheader()
        writer.writerows(rows)
    nmae = np.asarray([row["nmae"] for row in rows], dtype=float)
    summary = {
        "samples": len(rows),
        "global_nmae": total_abs / total_ref,
        "macro_nmae": float(nmae.mean()),
        "median_nmae": float(np.median(nmae)),
        "reference_root": str(args.reference_root),
        "prediction_root": str(args.prediction_root),
    }
    (args.out_dir / "metrics_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
