#!/usr/bin/env python3
"""Recover total charge density from EdenGNN DCD predictions for ABACUS.

The EdenGNN target is ``rho_converged - rho_one_step``.  For each sample this
script reconstructs ``rho_one_step`` from the converged cube and the stored
target DCD, then forms ``rho_one_step + predicted_DCD``.  The same positivity
clip and electron-count normalization used by the Charge3Net benchmark are
applied before writing ABACUS cube and binary restart files.
"""

from __future__ import annotations

import argparse
import csv
import pickle
from pathlib import Path

import numpy as np

from convert_charge3net_npy_to_abacus_restart import (
    BOHR_ANGSTROM,
    electron_count_raw,
    read_cube,
    write_cube,
    write_restart,
)


def convert_one(
    sample: str,
    pred_dir: Path,
    target_dir: Path,
    template_dir: Path,
    out_root: Path,
    project_dcd_neutrality: bool = False,
) -> dict:
    pred_path = pred_dir / f"{sample}.pkl.npy"
    target_path = target_dir / f"{sample}.pkl"
    template_path = template_dir / f"{sample}.cube"

    pred_dcd_e_a3 = np.load(pred_path).astype(np.float64)
    with target_path.open("rb") as handle:
        target_dcd_e_a3, atoms, _origin = pickle.load(handle)
    target_dcd_e_a3 = np.asarray(target_dcd_e_a3, dtype=np.float64)
    template = read_cube(template_path)
    shape = tuple(template["dims"])
    if pred_dcd_e_a3.shape != shape or target_dcd_e_a3.shape != shape:
        raise ValueError(
            f"{sample}: shapes pred={pred_dcd_e_a3.shape}, target={target_dcd_e_a3.shape}, cube={shape}"
        )

    converged_raw = np.asarray(template["data"], dtype=np.float64)
    converged_e_a3 = converged_raw / (BOHR_ANGSTROM**3)
    voxel_volume_a3 = atoms.get_volume() / float(np.prod(shape))
    pred_dcd_integral_raw = float(pred_dcd_e_a3.sum() * voxel_volume_a3)
    if project_dcd_neutrality:
        # A charge-transfer density must integrate to zero.  Projection is the
        # minimum-L2 constant correction and preserves all non-zero Fourier modes.
        pred_dcd_e_a3 = pred_dcd_e_a3 - pred_dcd_integral_raw / atoms.get_volume()
    one_step_e_a3 = converged_e_a3 - target_dcd_e_a3
    full_unprocessed_e_a3 = one_step_e_a3 + pred_dcd_e_a3
    full_clipped_e_a3 = np.maximum(full_unprocessed_e_a3, 0.0)
    full_raw = full_clipped_e_a3 * (BOHR_ANGSTROM**3)

    ref_nelec = electron_count_raw(converged_raw, template)
    pred_nelec_before = electron_count_raw(full_raw, template)
    if pred_nelec_before <= 0:
        raise ValueError(f"{sample}: non-positive reconstructed electron count {pred_nelec_before}")
    scale = ref_nelec / pred_nelec_before
    full_raw *= scale
    pred_nelec_after = electron_count_raw(full_raw, template)

    sample_dir = out_root / sample / "OUT.Scf-Spinoff"
    cube_path = sample_dir / "chg.cube"
    restart_path = sample_dir / "Scf-Spinoff-H-CHARGE-DENSITY.restart"
    write_cube(cube_path, template, full_raw, f"EdenGNN DCD reconstructed charge density for {sample}")
    n_restart_g = write_restart(restart_path, full_raw)

    full_mae = float(np.mean(np.abs(full_unprocessed_e_a3 - converged_e_a3)))
    return {
        "sample": sample,
        "pred_dcd_npy": str(pred_path),
        "target_dcd_pkl": str(target_path),
        "template_cube": str(template_path),
        "cube_path": str(cube_path),
        "restart_path": str(restart_path),
        "shape": "x".join(map(str, shape)),
        "n_restart_g": n_restart_g,
        "ref_nelec": ref_nelec,
        "pred_nelec_before_rescale": pred_nelec_before,
        "pred_nelec_after_rescale": pred_nelec_after,
        "scale": scale,
        "full_min_before_clip_e_a3": float(full_unprocessed_e_a3.min()),
        "full_min_after_clip_e_a3": float(full_clipped_e_a3.min()),
        "project_dcd_neutrality": project_dcd_neutrality,
        "pred_dcd_integral_raw_e": pred_dcd_integral_raw,
        "pred_dcd_integral_e": float(pred_dcd_e_a3.sum() * voxel_volume_a3),
        "target_dcd_integral_e": float(target_dcd_e_a3.sum() * voxel_volume_a3),
        "dcd_mae_e_a3": float(np.mean(np.abs(pred_dcd_e_a3 - target_dcd_e_a3))),
        "full_mae_e_a3_before_postprocess": full_mae,
        "full_nmape_percent_before_postprocess": full_mae * atoms.get_volume() / ref_nelec * 100.0,
        "restart_bytes": restart_path.stat().st_size,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids-file", type=Path, required=True)
    parser.add_argument("--pred-dir", type=Path, required=True)
    parser.add_argument("--target-dir", type=Path, required=True)
    parser.add_argument("--template-dir", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument(
        "--project-dcd-neutrality",
        action="store_true",
        help="subtract the predicted DCD cell average before reconstruction",
    )
    args = parser.parse_args()

    ids = [line.strip() for line in args.ids_file.read_text().splitlines() if line.strip()]
    rows = [
        convert_one(
            mid,
            args.pred_dir,
            args.target_dir,
            args.template_dir,
            args.out_root,
            project_dcd_neutrality=args.project_dcd_neutrality,
        )
        for mid in ids
    ]
    args.out_root.mkdir(parents=True, exist_ok=True)
    with (args.out_root / "manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(f"[edengnn-reconstruct] {row['sample']} scale={row['scale']:.8g} full_mae={row['full_mae_e_a3_before_postprocess']:.8g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
