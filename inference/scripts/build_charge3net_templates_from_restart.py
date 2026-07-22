#!/usr/bin/env python3
"""Build Charge3Net cube templates from ABACUS binary charge-density restarts.

The cube header/atoms/grid are taken from an existing ABACUS cube only as
metadata.  The density values written into the output cube are reconstructed
from the native ABACUS restart rho(G) coefficients, preserving double-precision
binary restart provenance for the test targets/templates.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from prepare_hcd_restart_density_dataset import parse_restart_rhog, rhog_to_cube_density_raw  # noqa: E402


def read_cube_header_and_shape(path: Path) -> tuple[list[str], tuple[int, int, int]]:
    lines = path.read_text(errors="replace").splitlines()
    if len(lines) < 6:
        raise ValueError(f"{path}: cube header too short")
    natoms = abs(int(lines[2].split()[0]))
    header = lines[: 6 + natoms]
    shape = tuple(abs(int(float(lines[3 + i].split()[0]))) for i in range(3))
    return header, shape


def write_cube(path: Path, header: list[str], density_raw: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    flat = np.asarray(density_raw, dtype=np.float64).ravel(order="C")
    with tmp.open("w") as handle:
        for i, line in enumerate(header):
            if i == 0:
                handle.write("ABACUS restart rho(G) reconstructed for Charge3Net test template\n")
            elif i == 1:
                handle.write("density values are reconstructed from Scf-Spinoff-H-CHARGE-DENSITY.restart\n")
            else:
                handle.write(line.rstrip() + "\n")
        for start in range(0, flat.size, 6):
            handle.write("".join(f" {value:22.14E}" for value in flat[start : start + 6]) + "\n")
    tmp.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids-file", type=Path, required=True)
    parser.add_argument("--restart-root", type=Path, required=True)
    parser.add_argument("--metadata-cube-root", type=Path, required=True)
    parser.add_argument("--out-cube-dir", type=Path, required=True)
    parser.add_argument("--manifest-cubes", type=Path, required=True)
    parser.add_argument("--probe-counts", type=Path, required=True)
    parser.add_argument("--split-json", type=Path, required=True)
    parser.add_argument("--summary-json", type=Path, required=True)
    args = parser.parse_args()

    ids = [line.strip() for line in args.ids_file.read_text().splitlines() if line.strip()]
    rows: list[dict[str, str | int]] = []
    cube_paths: list[str] = []
    for idx, sid in enumerate(ids, 1):
        restart = args.restart_root / sid / "OUT.Scf-Spinoff-H" / "Scf-Spinoff-H-CHARGE-DENSITY.restart"
        meta_cube = args.metadata_cube_root / sid / "OUT.Scf-Spinoff-H" / "chg.cube"
        out_cube = args.out_cube_dir / f"{sid}.cube"
        if not restart.exists():
            raise FileNotFoundError(restart)
        if not meta_cube.exists():
            raise FileNotFoundError(meta_cube)
        header, shape = read_cube_header_and_shape(meta_cube)
        parsed = parse_restart_rhog(restart.read_bytes())
        density_raw = rhog_to_cube_density_raw(parsed, shape)
        write_cube(out_cube, header, density_raw)
        cube_paths.append(str(out_cube.resolve()))
        rows.append(
            {
                "id": str(out_cube.resolve()),
                "Count": int(np.prod(shape)),
                "shape_x": shape[0],
                "shape_y": shape[1],
                "shape_z": shape[2],
                "restart": str(restart.resolve()),
                "npwtot": int(parsed["npwtot"]),
                "nspin": int(parsed["nspin"]),
                "density_dtype": "float64",
                "rhog_dtype": "complex128",
            }
        )
        if idx % 100 == 0:
            print(f"[restart-template] {idx}/{len(ids)}", flush=True)

    args.manifest_cubes.parent.mkdir(parents=True, exist_ok=True)
    args.manifest_cubes.write_text("\n".join(cube_paths) + "\n")
    with args.probe_counts.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "Count", "shape_x", "shape_y", "shape_z"])
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in ["id", "Count", "shape_x", "shape_y", "shape_z"]})
    args.split_json.write_text(json.dumps({"train": [], "validation": [], "test": list(range(len(ids)))}, separators=(",", ":")) + "\n")
    args.summary_json.write_text(json.dumps({
        "count": len(ids),
        "source": "ABACUS Scf-Spinoff-H-CHARGE-DENSITY.restart",
        "metadata_cube_root": str(args.metadata_cube_root.resolve()),
        "restart_root": str(args.restart_root.resolve()),
        "out_cube_dir": str(args.out_cube_dir.resolve()),
        "density_dtype": "float64",
        "rhog_dtype": "complex128",
    }, indent=2, sort_keys=True) + "\n")
    print(f"done restart-derived Charge3Net templates: {len(ids)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
