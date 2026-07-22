#!/usr/bin/env python3
"""Prepare a matrix-learning dataset from raw ABACUS tarballs.

This converter creates one directory per material with common structure metadata
and block-sparse matrices in a DeepH-like key convention:

    [Rx, Ry, Rz, atom_i + 1, atom_j + 1]

It does not expand charge-density cubes. Charge models should use the raw cube
path/member recorded in manifest metadata.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import tarfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import h5py
import numpy as np


BOHR_TO_ANG = 0.529177249


def material_id_from_tar_name(name: str) -> str:
    if name.endswith(".tar.gz"):
        return name[:-7]
    return Path(name).stem


def member_name(names: set[str], material_id: str, suffix: str) -> str:
    preferred = f"{material_id}/{suffix}"
    if preferred in names:
        return preferred
    matches = [name for name in names if name.endswith("/" + suffix) or name == suffix]
    if not matches:
        raise FileNotFoundError(f"Cannot find {suffix} in {material_id}")
    return matches[0]


def optional_member_name(names: set[str], material_id: str, suffixes: list[str]) -> str | None:
    for suffix in suffixes:
        try:
            return member_name(names, material_id, suffix)
        except FileNotFoundError:
            continue
    return None


def read_member_bytes(tf: tarfile.TarFile, name: str) -> bytes:
    fh = tf.extractfile(name)
    if fh is None:
        raise FileNotFoundError(name)
    return fh.read()


def load_npz_from_tar(tf: tarfile.TarFile, name: str) -> dict[str, np.ndarray]:
    with np.load(io.BytesIO(read_member_bytes(tf, name)), allow_pickle=False) as z:
        return {key: z[key] for key in z.files}


def parse_matrix_key(key: str) -> tuple[int, int, int, int, int] | None:
    # ABACUS NPZ key format: mat_i_j_Rx_Ry_Rz, with 0-based atom indices.
    if not key.startswith("mat_"):
        return None
    parts = key.split("_")
    if len(parts) != 6:
        return None
    i, j, rx, ry, rz = map(int, parts[1:])
    return rx, ry, rz, i + 1, j + 1


def orbital_l_list(orbital_info: np.ndarray) -> list[int]:
    # Rows are [zeta_index, l, m]. DeepH wants one l per radial zeta.
    # Preserve the basis order in the ABACUS NPZ metadata.
    seen: set[tuple[int, int]] = set()
    result: list[int] = []
    for row in orbital_info:
        pair = (int(row[0]), int(row[1]))
        if pair in seen:
            continue
        seen.add(pair)
        result.append(pair[1])
    return result


def symmetrize_matrix_source(source: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Add missing ABACUS Hermitian counterpart blocks.

    ABACUS output_HR0.npz can store only one side of atom-pair blocks. Readers
    reconstruct H(j,i,-R) from H(i,j,R)^T, so matrix-learning data must do the
    same before building graph edges.
    """
    result = dict(source)
    matrix_items: list[tuple[str, tuple[int, int, int, int, int], np.ndarray]] = []
    explicit_keys: set[tuple[int, int, int, int, int]] = set()
    for key, value in source.items():
        parsed = parse_matrix_key(key)
        if parsed is None:
            continue
        rx, ry, rz, i, j = parsed
        original = (i, j, rx, ry, rz)
        explicit_keys.add(original)
        matrix_items.append((key, original, value))

    for _key, (i, j, rx, ry, rz), value in matrix_items:
        reverse = (j, i, -rx, -ry, -rz)
        if reverse in explicit_keys or reverse == (i, j, rx, ry, rz):
            continue
        reverse_key = f"mat_{j - 1}_{i - 1}_{-rx}_{-ry}_{-rz}"
        result[reverse_key] = np.asarray(value).T
        explicit_keys.add(reverse)
    return result


def write_matrix_npz(source: dict[str, np.ndarray], out_path: Path) -> int:
    arrays: dict[str, np.ndarray] = {}
    for key, value in source.items():
        parsed = parse_matrix_key(key)
        if parsed is None:
            continue
        arrays[json.dumps(list(parsed))] = value
    np.savez_compressed(out_path, **arrays)
    return len(arrays)


def write_matrix_h5(source: dict[str, np.ndarray], out_path: Path) -> int:
    count = 0
    with h5py.File(out_path, "w") as h5:
        for key, value in source.items():
            parsed = parse_matrix_key(key)
            if parsed is None:
                continue
            h5[json.dumps(list(parsed))] = value
            count += 1
    return count


def convert_one(tar_path: Path, out_root: Path, symmetrize_matrices: bool) -> dict[str, Any]:
    material_id = material_id_from_tar_name(tar_path.name)
    out_dir = out_root / material_id
    row: dict[str, Any] = {
        "material_id": material_id,
        "tar_path": str(tar_path),
        "out_dir": str(out_dir),
        "ok": False,
        "error": "",
    }
    try:
        with tarfile.open(tar_path, "r:gz") as tf:
            names = set(tf.getnames())
            h_name = member_name(names, material_id, "output_HR0.npz")
            dm_name = optional_member_name(names, material_id, ["output_DM0.npz"])
            s_name = member_name(names, material_id, "output_SR.npz")
            charge_name = optional_member_name(
                names,
                material_id,
                ["OUT.Scf-Spinoff/SPIN1_CHG.cube", "OUT.Scf-Spinoff-H/chg.cube"],
            )

            h_npz = load_npz_from_tar(tf, h_name)
            dm_npz = load_npz_from_tar(tf, dm_name) if dm_name is not None else None
            s_npz = load_npz_from_tar(tf, s_name)
            if symmetrize_matrices:
                h_npz = symmetrize_matrix_source(h_npz)
                s_npz = symmetrize_matrix_source(s_npz)
                if dm_npz is not None:
                    dm_npz = symmetrize_matrix_source(dm_npz)

            lattice_bohr = np.asarray(h_npz["lattice_vectors"], dtype=float).reshape(3, 3)
            lattice_ang = lattice_bohr * BOHR_TO_ANG
            atom_info = np.asarray(h_npz["atom_info"], dtype=float)
            type_indices = atom_info[:, 0].astype(int)
            atomic_numbers = atom_info[:, 1].astype(int)
            frac_coords = atom_info[:, 2:5]
            cart_coords = frac_coords @ lattice_ang

            out_dir.mkdir(parents=True, exist_ok=True)
            np.savetxt(out_dir / "lat.dat", lattice_ang.T)
            np.savetxt(out_dir / "rlat.dat", np.linalg.inv(lattice_ang) * 2 * np.pi)
            np.savetxt(out_dir / "site_positions.dat", cart_coords.T)
            np.savetxt(out_dir / "frac_positions.dat", frac_coords.T)
            np.savetxt(out_dir / "element.dat", atomic_numbers, fmt="%d")

            orbital_by_type: dict[int, list[int]] = {}
            for type_idx in sorted(set(type_indices.tolist())):
                key = f"orbital_info_{type_idx}"
                orbital_by_type[type_idx] = orbital_l_list(np.asarray(h_npz[key]))
            with (out_dir / "orbital_types.dat").open("w") as fh:
                for type_idx in type_indices:
                    fh.write(" ".join(str(l) for l in orbital_by_type[int(type_idx)]) + "\n")

            h_blocks = write_matrix_npz(h_npz, out_dir / "rh.npz")
            dm_blocks = write_matrix_npz(dm_npz, out_dir / "rdm.npz") if dm_npz is not None else 0
            s_blocks = write_matrix_npz(s_npz, out_dir / "rs.npz")
            write_matrix_h5(h_npz, out_dir / "hamiltonians.h5")
            if dm_npz is not None:
                write_matrix_h5(dm_npz, out_dir / "density_matrices.h5")
            write_matrix_h5(s_npz, out_dir / "overlaps.h5")

            info = {
                "material_id": material_id,
                "nsites": int(len(atomic_numbers)),
                "atomic_numbers": atomic_numbers.tolist(),
                "isorthogonal": False,
                "isspinful": False,
                "h_blocks": h_blocks,
                "dm_blocks": dm_blocks,
                "s_blocks": s_blocks,
                "charge_cube_member": charge_name,
                "has_dm": dm_npz is not None,
                "units": {"lat.dat": "angstrom", "site_positions.dat": "angstrom"},
            }
            # Number of basis functions is available directly from orbital_info rows.
            info["norbits"] = int(sum(len(np.asarray(h_npz[f"orbital_info_{int(t)}"])) for t in type_indices))
            (out_dir / "info.json").write_text(json.dumps(info, indent=2, sort_keys=True) + "\n")

            row.update(
                ok=True,
                nsites=info["nsites"],
                norbits=info["norbits"],
                h_blocks=h_blocks,
                dm_blocks=dm_blocks,
                s_blocks=s_blocks,
            )
    except Exception as exc:  # noqa: BLE001
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row


def load_tar_paths(list_file: Path, raw_dir: Path, limit: int | None) -> list[Path]:
    names = [line.strip() for line in list_file.read_text().splitlines() if line.strip()]
    if limit is not None:
        names = names[:limit]
    return [raw_dir / name for name in names]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--list-file", default="data/processed/qa/train_1000_success.txt")
    parser.add_argument("--raw-dir", default="data/raw_abacus")
    parser.add_argument("--out-root", default="data/processed/matrix_dataset")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--symmetrize-matrices",
        action="store_true",
        help="Expand missing (j,i,-R) blocks from ABACUS matrix NPZ files before writing rh/rdm/rs.",
    )
    args = parser.parse_args()

    list_file = Path(args.list_file)
    raw_dir = Path(args.raw_dir)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    tar_paths = load_tar_paths(list_file, raw_dir, args.limit)

    if args.workers <= 1:
        rows = [convert_one(path, out_root, args.symmetrize_matrices) for path in tar_paths]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            rows = list(
                executor.map(
                    convert_one,
                    tar_paths,
                    [out_root] * len(tar_paths),
                    [args.symmetrize_matrices] * len(tar_paths),
                )
            )

    manifest_path = out_root / "manifest.csv"
    fieldnames = sorted({key for row in rows for key in row})
    with manifest_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    ok = sum(bool(row["ok"]) for row in rows)
    summary = {"total": len(rows), "ok": ok, "failed": len(rows) - ok, "manifest": str(manifest_path)}
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
