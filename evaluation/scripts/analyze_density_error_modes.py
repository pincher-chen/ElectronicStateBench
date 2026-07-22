#!/usr/bin/env python3
"""Analyze spatial density-error modes for ABACUS true/predicted cube pairs."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


def read_cube(path: Path) -> dict:
    lines = path.read_text(errors="replace").splitlines()
    natoms = int(lines[2].split()[0])
    grid = np.array([int(lines[i].split()[0]) for i in range(3, 6)], dtype=int)
    voxel = np.array(
        [[float(x) for x in lines[i].split()[1:4]] for i in range(3, 6)],
        dtype=float,
    )
    atoms = []
    for line in lines[6 : 6 + natoms]:
        parts = line.split()
        atoms.append(
            {
                "z": int(parts[0]),
                "charge": float(parts[1]),
                "pos_bohr": np.array([float(x) for x in parts[2:5]], dtype=float),
            }
        )
    raw = np.array(
        [float(x) for line in lines[6 + natoms :] for x in line.split()],
        dtype=np.float64,
    )
    n = int(np.prod(grid))
    if raw.size != n:
        raise ValueError(f"{path}: expected {n} values, found {raw.size}")
    data = raw.reshape(tuple(grid), order="C")
    cell = voxel * grid[:, None]
    volume_bohr3 = abs(float(np.linalg.det(cell)))
    dv = volume_bohr3 / n
    return {
        "path": path,
        "grid": tuple(int(x) for x in grid),
        "voxel": voxel,
        "cell": cell,
        "atoms": atoms,
        "rho": data,
        "dv": dv,
        "volume_bohr3": volume_bohr3,
    }


def minimum_image_distances_bohr(cube: dict) -> np.ndarray:
    grid = cube["grid"]
    voxel = cube["voxel"]
    cell = cube["cell"]
    inv_cell = np.linalg.inv(cell)
    atoms_frac = np.array([atom["pos_bohr"] @ inv_cell for atom in cube["atoms"]])
    min_d2 = np.full(grid, np.inf, dtype=np.float64)

    # Build one coordinate slab at a time to control memory.
    jy, kz = np.meshgrid(np.arange(grid[1]), np.arange(grid[2]), indexing="ij")
    yz_frac = np.stack(
        [
            np.zeros_like(jy, dtype=np.float64),
            jy.astype(np.float64) / grid[1],
            kz.astype(np.float64) / grid[2],
        ],
        axis=-1,
    )
    for ix in range(grid[0]):
        frac = yz_frac.copy()
        frac[..., 0] = ix / grid[0]
        slab_min = np.full((grid[1], grid[2]), np.inf, dtype=np.float64)
        for atom_frac in atoms_frac:
            df = frac - atom_frac
            df -= np.round(df)
            cart = df @ cell
            d2 = np.sum(cart * cart, axis=-1)
            slab_min = np.minimum(slab_min, d2)
        min_d2[ix, :, :] = slab_min
    return np.sqrt(min_d2)


def safe_ratio(num: float, den: float) -> float:
    return float(num / den) if abs(den) > 1e-30 else float("nan")


def region_error(abs_delta: np.ndarray, true_rho: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    if not np.any(mask):
        return float("nan"), float("nan")
    l1 = float(abs_delta[mask].sum())
    denom = float(true_rho[mask].sum())
    frac_abs = float(l1 / max(float(abs_delta.sum()), 1e-30))
    return safe_ratio(l1, denom), frac_abs


def fft_band_errors(delta: np.ndarray, true_rho: np.ndarray, low_frac: float) -> dict:
    # Parseval-compatible relative L2 errors over Fourier coefficients.
    d_fft = np.fft.fftn(delta)
    t_fft = np.fft.fftn(true_rho)
    shape = np.array(delta.shape)
    freqs = np.meshgrid(
        *[np.fft.fftfreq(n) * n for n in delta.shape],
        indexing="ij",
    )
    kr = np.sqrt(sum(f * f for f in freqs))
    kmax = float(np.sqrt(np.sum((shape / 2.0) ** 2)))
    low = kr <= low_frac * kmax
    high = ~low
    return {
        f"fft_low_l2_rel_{low_frac:g}": safe_ratio(
            float(np.sum(np.abs(d_fft[low]) ** 2) ** 0.5),
            float(np.sum(np.abs(t_fft[low]) ** 2) ** 0.5),
        ),
        f"fft_high_l2_rel_{low_frac:g}": safe_ratio(
            float(np.sum(np.abs(d_fft[high]) ** 2) ** 0.5),
            float(np.sum(np.abs(t_fft[high]) ** 2) ** 0.5),
        ),
        f"fft_low_abs_frac_{low_frac:g}": safe_ratio(
            float(np.sum(np.abs(d_fft[low]) ** 2)),
            float(np.sum(np.abs(d_fft) ** 2)),
        ),
    }


def analyze_sample(sample: str, true_cube: Path, pred_cube: Path, low_frac: float) -> dict:
    true = read_cube(true_cube)
    pred = read_cube(pred_cube)
    if true["grid"] != pred["grid"]:
        raise ValueError(f"{sample}: grid mismatch {true['grid']} vs {pred['grid']}")
    true_rho = true["rho"]
    pred_rho = pred["rho"]

    scale = float(true_rho.sum() / pred_rho.sum())
    pred_scaled = pred_rho * scale
    delta = pred_scaled - true_rho
    abs_delta = np.abs(delta)

    dist = minimum_image_distances_bohr(true)
    bohr_per_ang = 1.889726124565062
    near1 = dist <= 1.0 * bohr_per_ang
    near2 = dist <= 2.0 * bohr_per_ang
    far2 = dist > 2.0 * bohr_per_ang
    q10 = float(np.quantile(true_rho, 0.10))
    q50 = float(np.quantile(true_rho, 0.50))
    low_density = true_rho <= q10
    mid_density = (true_rho > q10) & (true_rho <= q50)
    high_density = true_rho > q50

    total_abs = float(abs_delta.sum())
    total_true = float(true_rho.sum())
    signed_integral = float(delta.sum() * true["dv"])
    abs_integral = float(abs_delta.sum() * true["dv"])

    row = {
        "sample": sample,
        "grid": "x".join(str(x) for x in true["grid"]),
        "n_grid": int(np.prod(true["grid"])),
        "scale_pred_to_true_sum": scale,
        "global_nmae": safe_ratio(total_abs, total_true),
        "signed_charge_error": signed_integral,
        "abs_charge_error": abs_integral,
        "true_charge": float(true_rho.sum() * true["dv"]),
        "pred_charge_scaled": float(pred_scaled.sum() * true["dv"]),
        "rho_true_min": float(true_rho.min()),
        "rho_pred_min": float(pred_scaled.min()),
        "rho_true_max": float(true_rho.max()),
        "rho_pred_max": float(pred_scaled.max()),
    }
    for name, mask in [
        ("near_atom_1A", near1),
        ("near_atom_2A", near2),
        ("far_atom_gt2A", far2),
        ("low_density_q10", low_density),
        ("mid_density_q10_q50", mid_density),
        ("high_density_gt_q50", high_density),
    ]:
        nmae, abs_frac = region_error(abs_delta, true_rho, mask)
        row[f"{name}_nmae"] = nmae
        row[f"{name}_abs_error_frac"] = abs_frac
        row[f"{name}_grid_frac"] = float(mask.mean())
    row.update(fft_band_errors(delta, true_rho, low_frac))
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", nargs="+", required=True)
    parser.add_argument("--true-root", type=Path, required=True)
    parser.add_argument("--pred-root", type=Path, required=True)
    parser.add_argument("--sanity-csv", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--low-frac", type=float, default=0.10)
    args = parser.parse_args()

    rows = []
    for sample in args.samples:
        rows.append(
            analyze_sample(
                sample,
                args.true_root / sample / "OUT.Scf-Spinoff-H" / "chg.cube",
                args.pred_root / sample / "chg.cube",
                args.low_frac,
            )
        )

    if args.sanity_csv and args.sanity_csv.exists():
        sanity_rows = {row["sample"]: row for row in csv.DictReader(args.sanity_csv.open())}
        for row in rows:
            sanity = sanity_rows.get(row["sample"], {})
            for key in [
                "cold_iter",
                "true_iter",
                "rescaled_iter",
                "true_delta_vs_cold",
                "rescaled_delta_vs_cold",
                "cold_first_drho",
                "true_first_drho",
                "rescaled_first_drho",
            ]:
                row[key] = sanity.get(key, "")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
