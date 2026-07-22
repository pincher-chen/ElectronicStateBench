#!/usr/bin/env python3
"""Evaluate the one-step charge reference implied by DCD targets."""

from __future__ import annotations

import argparse
import csv
import json
import pickle
from pathlib import Path

import numpy as np

BOHR_ANGSTROM = 0.529177210903


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids-file", required=True, type=Path)
    parser.add_argument("--dcd-target-root", required=True, type=Path)
    parser.add_argument("--template-dir", required=True, type=Path, help="Converged restart-derived cube templates.")
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args(); args.out_dir.mkdir(parents=True, exist_ok=True)
    total_abs = total_ref = 0.0; rows = []
    sample_ids = [line.strip() for line in args.ids_file.read_text().splitlines() if line.strip()]
    for index, mid in enumerate(sample_ids, start=1):
        with (args.dcd_target_root / f"{mid}.pkl").open("rb") as handle:
            dcd, _atoms, _origin = pickle.load(handle)
        cube_lines = (args.template_dir / f"{mid}.cube").read_text(errors="replace").splitlines()
        natoms = abs(int(cube_lines[2].split()[0]))
        converged = np.fromstring("\n".join(cube_lines[6 + natoms :]), sep=" ", dtype=np.float64)
        dcd = np.asarray(dcd, dtype=np.float64) * (BOHR_ANGSTROM**3)
        abs_sum, ref_l1 = float(np.abs(dcd).sum()), float(np.abs(converged).sum())
        total_abs += abs_sum; total_ref += ref_l1
        rows.append({"material_id": mid, "nmae": abs_sum / ref_l1, "numel": dcd.size})
        if index % 100 == 0: print(f"samples={index} global_nmae={total_abs / total_ref:.12g}", flush=True)
    values = np.asarray([row["nmae"] for row in rows])
    with (args.out_dir / "per_sample_nmae.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["material_id", "nmae", "numel"]); writer.writeheader(); writer.writerows(rows)
    summary = {"samples": len(rows), "global_nmae": total_abs / total_ref,
               "macro_nmae": float(values.mean()), "median_nmae": float(np.median(values))}
    (args.out_dir / "metrics_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True)); return 0


if __name__ == "__main__":
    raise SystemExit(main())
