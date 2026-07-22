#!/usr/bin/env python3
"""Convert ChargE3Net density predictions to ABACUS cube and charge restart files."""

from __future__ import annotations

import argparse
import csv
import struct
from pathlib import Path

import numpy as np

from prepare_hcd_restart_density_dataset import parse_restart_rhog, rhog_to_cube_density_raw


BOHR_ANGSTROM = 0.529177210903


def read_cube(path: Path) -> dict:
    lines = path.read_text().splitlines()
    if len(lines) < 6:
        raise ValueError(f"{path}: cube header is too short")
    natoms = abs(int(lines[2].split()[0]))
    dims = tuple(int(lines[3 + i].split()[0]) for i in range(3))
    vectors = np.array([[float(x) for x in lines[3 + i].split()[1:4]] for i in range(3)], dtype=np.float64)
    header = lines[: 6 + natoms]
    data = np.fromstring("\n".join(lines[6 + natoms :]), sep=" ", dtype=np.float64)
    expected = int(np.prod(dims))
    if data.size != expected:
        raise ValueError(f"{path}: expected {expected} cube values, got {data.size}")
    return {
        "header": header,
        "natoms": natoms,
        "dims": dims,
        "vectors": vectors,
        "data": data.reshape(dims),
    }


def voxel_volume_bohr3(cube: dict) -> float:
    return abs(float(np.linalg.det(cube["vectors"])))


def electron_count_raw(cube_data_e_bohr3: np.ndarray, cube: dict) -> float:
    return float(np.sum(cube_data_e_bohr3, dtype=np.float64) * voxel_volume_bohr3(cube))


def write_cube(path: Path, template: dict, raw_density_e_bohr3: np.ndarray, comment: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = list(template["header"])
    header[0] = comment
    with path.open("w") as handle:
        for line in header:
            handle.write(line.rstrip() + "\n")
        flat = raw_density_e_bohr3.ravel()
        for start in range(0, flat.size, 6):
            handle.write(" ".join(f"{value:.16e}" for value in flat[start : start + 6]) + "\n")


def miller_axis(n: int) -> list[int]:
    half = n // 2
    return [i if i <= half else i - n for i in range(n)]


def write_record_ints(handle, values: list[int]) -> None:
    handle.write(struct.pack("i", len(values)))
    handle.write(struct.pack(f"{len(values)}i", *values))
    handle.write(struct.pack("i", len(values)))


def write_record_doubles(handle, values: list[float]) -> None:
    handle.write(struct.pack("i", len(values)))
    handle.write(struct.pack(f"{len(values)}d", *values))
    handle.write(struct.pack("i", len(values)))


def write_record_complex128(handle, values: np.ndarray) -> None:
    flat = np.empty(values.size * 2, dtype=np.float64)
    flat[0::2] = values.real.ravel()
    flat[1::2] = values.imag.ravel()
    handle.write(struct.pack("i", values.size))
    handle.write(flat.tobytes())
    handle.write(struct.pack("i", values.size))


def write_restart(path: Path, raw_density_e_bohr3: np.ndarray) -> int:
    rho = np.asarray(raw_density_e_bohr3, dtype=np.float64)
    nx, ny, nz = (int(v) for v in rho.shape)
    rhog_grid = np.fft.fftn(rho) / rho.size
    xs, ys, zs = miller_axis(nx), miller_axis(ny), miller_axis(nz)

    miller: list[tuple[int, int, int]] = []
    rhog = np.empty(nx * ny * nz, dtype=np.complex128)
    idx = 0
    for ix, mx in enumerate(xs):
        for iy, my in enumerate(ys):
            for iz, mz in enumerate(zs):
                miller.append((mx, my, mz))
                rhog[idx] = rhog_grid[ix, iy, iz]
                idx += 1

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        write_record_ints(handle, [0, len(miller), 1])
        write_record_doubles(handle, [0.0] * 9)
        write_record_ints(handle, [x for triple in miller for x in triple])
        write_record_complex128(handle, rhog)
    return len(miller)


def convert_one(
    sample: str,
    pred_npy: Path,
    template_cube: Path,
    out_root: Path,
    reference_restart: Path | None = None,
) -> dict:
    template = read_cube(template_cube)
    pred_e_a3 = np.load(pred_npy).astype(np.float64)
    if tuple(pred_e_a3.shape) != tuple(template["dims"]):
        raise ValueError(f"{sample}: prediction shape {pred_e_a3.shape} != target cube shape {template['dims']}")

    pred_min_before = float(np.min(pred_e_a3))
    pred_e_a3 = np.maximum(pred_e_a3, 0.0)
    pred_raw = pred_e_a3 * (BOHR_ANGSTROM**3)

    if reference_restart is not None:
        parsed = parse_restart_rhog(reference_restart.read_bytes())
        ref_raw = rhog_to_cube_density_raw(parsed, tuple(template["dims"])).astype(np.float64)
        reference_source = "abacus_restart_float64_complex128"
    else:
        ref_raw = template["data"].astype(np.float64)
        reference_source = "template_cube_text"
    ref_nelec = electron_count_raw(ref_raw, template)
    pred_nelec_before = electron_count_raw(pred_raw, template)
    if pred_nelec_before <= 0:
        raise ValueError(f"{sample}: predicted electron count is non-positive: {pred_nelec_before}")
    scale = ref_nelec / pred_nelec_before
    pred_raw *= scale
    pred_nelec_after = electron_count_raw(pred_raw, template)

    sample_dir = out_root / sample / "OUT.Scf-Spinoff"
    cube_path = sample_dir / "chg.cube"
    restart_path = sample_dir / "Scf-Spinoff-H-CHARGE-DENSITY.restart"
    write_cube(cube_path, template, pred_raw, f"Charge3Net restart-density prediction for {sample}")
    n_restart_g = write_restart(restart_path, pred_raw)

    return {
        "sample": sample,
        "pred_npy": str(pred_npy),
        "template_cube": str(template_cube),
        "reference_restart": "" if reference_restart is None else str(reference_restart),
        "reference_source": reference_source,
        "cube_path": str(cube_path),
        "restart_path": str(restart_path),
        "shape": "x".join(str(v) for v in pred_e_a3.shape),
        "same_shape": "1",
        "dtype_prediction_loaded": "float64",
        "restart_rho_dtype": "float64",
        "restart_rhog_dtype": "complex128",
        "n_restart_g": str(n_restart_g),
        "ref_nelec": f"{ref_nelec:.16g}",
        "pred_nelec_before_rescale": f"{pred_nelec_before:.16g}",
        "pred_nelec_after_rescale": f"{pred_nelec_after:.16g}",
        "scale": f"{scale:.16g}",
        "pred_min_before_clip_e_a3": f"{pred_min_before:.16g}",
        "pred_min_after_clip_e_a3": f"{float(np.min(pred_e_a3)):.16g}",
        "pred_raw_min_e_bohr3": f"{float(np.min(pred_raw)):.16g}",
        "pred_raw_max_e_bohr3": f"{float(np.max(pred_raw)):.16g}",
        "restart_bytes": str(restart_path.stat().st_size),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids-file", type=Path, required=True)
    parser.add_argument("--pred-dir", type=Path, required=True, help="Directory containing <id>.cube.npy")
    parser.add_argument("--template-dir", type=Path, required=True, help="Directory containing <id>.cube")
    parser.add_argument(
        "--reference-restart-root",
        type=Path,
        default=None,
        help="Optional root containing <id>/OUT.Scf-Spinoff-H/Scf-Spinoff-H-CHARGE-DENSITY.restart for double-precision reference electron counts.",
    )
    parser.add_argument("--out-root", type=Path, required=True)
    args = parser.parse_args()

    samples = [line.strip() for line in args.ids_file.read_text().splitlines() if line.strip()]
    rows = []
    for sample in samples:
        rows.append(
            convert_one(
                sample,
                args.pred_dir / f"{sample}.cube.npy",
                args.template_dir / f"{sample}.cube",
                args.out_root,
                None
                if args.reference_restart_root is None
                else args.reference_restart_root
                / sample
                / "OUT.Scf-Spinoff-H"
                / "Scf-Spinoff-H-CHARGE-DENSITY.restart",
            )
        )
        print(f"[convert_charge3net] {sample} restart={rows[-1]['restart_path']} scale={rows[-1]['scale']}", flush=True)

    args.out_root.mkdir(parents=True, exist_ok=True)
    with (args.out_root / "manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
