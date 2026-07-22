#!/usr/bin/env python3
"""Analyze periodic Hartree-potential proxy errors from density cube differences."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


BOHR_PER_ANG = 1.889726124565062
HARTREE_TO_EV = 27.211386245988


def read_cube(path: Path) -> dict:
    lines = path.read_text(errors="replace").splitlines()
    natoms = int(lines[2].split()[0])
    grid = np.array([int(lines[i].split()[0]) for i in range(3, 6)], dtype=int)
    voxel = np.array(
        [[float(x) for x in lines[i].split()[1:4]] for i in range(3, 6)],
        dtype=np.float64,
    )
    raw = np.array(
        [float(x) for line in lines[6 + natoms :] for x in line.split()],
        dtype=np.float64,
    )
    n = int(np.prod(grid))
    if raw.size != n:
        raise ValueError(f"{path}: expected {n} values, found {raw.size}")
    rho = raw.reshape(tuple(grid), order="C")
    cell = voxel * grid[:, None]
    volume = abs(float(np.linalg.det(cell)))
    return {"rho": rho, "grid": tuple(int(x) for x in grid), "cell": cell, "volume": volume}


def reciprocal_vectors(cell: np.ndarray) -> np.ndarray:
    # Rows are reciprocal vectors in bohr^-1, with 2pi convention.
    return 2.0 * np.pi * np.linalg.inv(cell).T


def hartree_potential_from_delta_rho(delta_rho: np.ndarray, cell: np.ndarray, volume: float) -> np.ndarray:
    """Return periodic Hartree potential for zero-mean delta rho in Hartree/e."""
    grid = np.array(delta_rho.shape, dtype=int)
    delta = delta_rho - delta_rho.mean()
    rho_g = np.fft.fftn(delta)

    b = reciprocal_vectors(cell)
    freq = [np.fft.fftfreq(n) * n for n in grid]
    h, k, l = np.meshgrid(*freq, indexing="ij")
    gx = h * b[0, 0] + k * b[1, 0] + l * b[2, 0]
    gy = h * b[0, 1] + k * b[1, 1] + l * b[2, 1]
    gz = h * b[0, 2] + k * b[1, 2] + l * b[2, 2]
    g2 = gx * gx + gy * gy + gz * gz

    v_g = np.zeros_like(rho_g, dtype=np.complex128)
    mask = g2 > 1e-18
    # FFT coefficients are sums over grid. Convert to Fourier-series rho_G by /N,
    # then inverse FFT expects sums, so multiply by N again after applying kernel.
    ngrid = float(np.prod(grid))
    v_g[mask] = 4.0 * np.pi * rho_g[mask] / g2[mask]
    v = np.fft.ifftn(v_g).real
    # The FFT normalization cancels. delta_rho is in e/bohr^3, g in bohr^-1,
    # so v is Hartree/e.
    return v


def safe_ratio(num: float, den: float) -> float:
    return float(num / den) if abs(den) > 1e-30 else float("nan")


def analyze_sample(sample: str, true_cube: Path, pred_cube: Path) -> dict:
    true = read_cube(true_cube)
    pred = read_cube(pred_cube)
    if true["grid"] != pred["grid"]:
        raise ValueError(f"{sample}: grid mismatch")
    true_rho = true["rho"]
    pred_rho = pred["rho"]
    scale = float(true_rho.sum() / pred_rho.sum())
    pred_scaled = pred_rho * scale
    delta = pred_scaled - true_rho
    delta_zero = delta - delta.mean()
    v = hartree_potential_from_delta_rho(delta_zero, true["cell"], true["volume"])

    # Compare against true Hartree potential scale, zero-mean as a rough relative metric.
    v_true = hartree_potential_from_delta_rho(true_rho - true_rho.mean(), true["cell"], true["volume"])
    v_ev = v * HARTREE_TO_EV
    v_true_ev = v_true * HARTREE_TO_EV
    return {
        "sample": sample,
        "delta_rho_l1_rel": safe_ratio(float(np.abs(delta).sum()), float(true_rho.sum())),
        "delta_rho_l2_rel": safe_ratio(float(np.linalg.norm(delta.ravel())), float(np.linalg.norm(true_rho.ravel()))),
        "hartree_mae_ev": float(np.mean(np.abs(v_ev))),
        "hartree_rmse_ev": float(np.sqrt(np.mean(v_ev * v_ev))),
        "hartree_max_abs_ev": float(np.max(np.abs(v_ev))),
        "hartree_l2_rel": safe_ratio(float(np.linalg.norm(v_ev.ravel())), float(np.linalg.norm(v_true_ev.ravel()))),
        "hartree_p95_abs_ev": float(np.quantile(np.abs(v_ev), 0.95)),
        "hartree_p99_abs_ev": float(np.quantile(np.abs(v_ev), 0.99)),
        "delta_rho_signed_charge": float(delta.sum() * true["volume"] / np.prod(true["grid"])),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", nargs="+", required=True)
    parser.add_argument("--true-root", type=Path, required=True)
    parser.add_argument("--pred-root", type=Path, required=True)
    parser.add_argument("--sanity-csv", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows = [
        analyze_sample(
            sample,
            args.true_root / sample / "OUT.Scf-Spinoff-H" / "chg.cube",
            args.pred_root / sample / "chg.cube",
        )
        for sample in args.samples
    ]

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
