#!/usr/bin/env python3
"""Merge ABACUS output_DM0.npz tarballs into an existing matrix dataset tree.

The HCD Hamiltonian matrix subset (`smoke/matrix`) was built without DM blocks.
Remote DM packs contain only `<id>/output_DM0.npz`. This script copies/links the
existing H/S/structure files and adds `rdm.npz` + `density_matrices.h5`.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import tarfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from prepare_matrix_dataset import (
    material_id_from_tar_name,
    symmetrize_matrix_source,
    write_matrix_h5,
    write_matrix_npz,
)


COMMON_LINK_FILES = [
    "lat.dat",
    "rlat.dat",
    "element.dat",
    "site_positions.dat",
    "frac_positions.dat",
    "orbital_types.dat",
    "rh.npz",
    "rs.npz",
    "hamiltonians.h5",
    "overlaps.h5",
]


def link_file(source: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() or dest.is_symlink():
        return
    try:
        os.link(source, dest)
    except OSError:
        dest.symlink_to(source.resolve())


def load_names(list_file: Path, limit: int | None) -> list[str]:
    names = [line.strip() for line in list_file.read_text().splitlines() if line.strip()]
    if limit is not None:
        names = names[:limit]
    return names


def extract_dm_npz(tar_path: Path, material_id: str) -> dict[str, np.ndarray]:
    with tarfile.open(tar_path, "r:gz") as tf:
        member = f"{material_id}/output_DM0.npz"
        if member not in tf.getnames():
            matches = [name for name in tf.getnames() if name.endswith("/output_DM0.npz")]
            if not matches:
                raise FileNotFoundError(f"No output_DM0.npz in {tar_path}")
            member = matches[0]
        payload = tf.extractfile(member)
        if payload is None:
            raise FileNotFoundError(member)
        with np.load(io.BytesIO(payload.read()), allow_pickle=False) as z:
            return {key: z[key] for key in z.files}


def merge_one(
    tar_name: str,
    matrix_root: Path,
    dm_tar_root: Path,
    out_root: Path,
    symmetrize_dm: bool,
) -> dict[str, Any]:
    material_id = material_id_from_tar_name(tar_name)
    src_dir = matrix_root / material_id
    out_dir = out_root / material_id
    tar_path = dm_tar_root / tar_name
    row: dict[str, Any] = {
        "material_id": material_id,
        "tar_path": str(tar_path),
        "matrix_src": str(src_dir),
        "out_dir": str(out_dir),
        "ok": False,
        "error": "",
    }
    try:
        if not src_dir.is_dir():
            raise FileNotFoundError(f"Missing matrix source directory: {src_dir}")
        if not tar_path.is_file():
            raise FileNotFoundError(f"Missing DM tarball: {tar_path}")

        out_dir.mkdir(parents=True, exist_ok=True)
        for filename in COMMON_LINK_FILES:
            link_file(src_dir / filename, out_dir / filename)

        dm_npz = extract_dm_npz(tar_path, material_id)
        if symmetrize_dm:
            dm_npz = symmetrize_matrix_source(dm_npz)
        dm_blocks = write_matrix_npz(dm_npz, out_dir / "rdm.npz")
        write_matrix_h5(dm_npz, out_dir / "density_matrices.h5")

        info = json.loads((src_dir / "info.json").read_text())
        info["has_dm"] = True
        info["dm_blocks"] = dm_blocks
        info["dm_tar"] = str(tar_path)
        info["dm_symmetrized"] = bool(symmetrize_dm)
        (out_dir / "info.json").write_text(json.dumps(info, indent=2, sort_keys=True) + "\n")

        row.update(ok=True, dm_blocks=dm_blocks, nsites=info.get("nsites"), norbits=info.get("norbits"))
    except Exception as exc:  # noqa: BLE001
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--list-file",
        default="/path/to/rhoHD-43K/processed/legacy_hcd_processed/lists/smoke/hcd.txt",
    )
    parser.add_argument(
        "--matrix-root",
        default="/path/to/rhoHD-43K/processed/legacy_hcd_processed/smoke/matrix",
    )
    parser.add_argument(
        "--dm-tar-root",
        default="/path/to/rhoHD-43K/raw/abacus_original/converged_dm",
    )
    parser.add_argument(
        "--out-root",
        default="/path/to/rhoHD-43K/processed/legacy_hcd_processed/smoke/matrix_dm",
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--symmetrize-dm",
        action="store_true",
        help="Add missing D(j,i,-R)=D(i,j,R)^T blocks before writing rdm.npz.",
    )
    args = parser.parse_args()

    list_file = Path(args.list_file)
    matrix_root = Path(args.matrix_root)
    dm_tar_root = Path(args.dm_tar_root)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    names = load_names(list_file, args.limit)
    tasks = [(name, matrix_root, dm_tar_root, out_root, args.symmetrize_dm) for name in names]
    if args.workers <= 1:
        rows = [merge_one(*task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            rows = list(
                executor.map(
                    merge_one,
                    [t[0] for t in tasks],
                    [t[1] for t in tasks],
                    [t[2] for t in tasks],
                    [t[3] for t in tasks],
                    [t[4] for t in tasks],
                )
            )

    manifest = out_root / "manifest.csv"
    fieldnames = sorted({key for row in rows for key in row})
    with manifest.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "total": len(rows),
        "ok": sum(bool(row["ok"]) for row in rows),
        "failed": sum(not bool(row["ok"]) for row in rows),
        "list_file": str(list_file),
        "matrix_root": str(matrix_root),
        "dm_tar_root": str(dm_tar_root),
        "out_root": str(out_root),
        "symmetrize_dm": bool(args.symmetrize_dm),
    }
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
