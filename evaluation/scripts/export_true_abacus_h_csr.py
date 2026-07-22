#!/usr/bin/env python3
"""Export ABACUS true output_HR0.npz files as init_chg=hr CSR files."""

from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np


BOHR_TO_ANGSTROM = 0.529177210903

ELEMENT_SYMBOLS = [
    "",
    "H", "He",
    "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar",
    "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr",
    "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
    "In", "Sn", "Sb", "Te", "I", "Xe",
    "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy",
    "Ho", "Er", "Tm", "Yb", "Lu",
    "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn",
    "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf",
    "Es", "Fm", "Md", "No", "Lr",
]


MAT_RE = re.compile(r"^mat_(\d+)_(\d+)_(-?\d+)_(-?\d+)_(-?\d+)$")


def format_values(values: Iterable[float], per_line: int, float_values: bool) -> list[str]:
    lines: list[str] = []
    current: list[str] = []
    for idx, value in enumerate(values):
        if idx > 0 and idx % per_line == 0:
            lines.append("".join(current))
            current = []
        if float_values:
            current.append(f" {float(value):.8e}")
        else:
            current.append(f" {int(value)}")
    if current:
        lines.append("".join(current))
    return lines


def dense_to_csr(dense: np.ndarray, threshold: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    matrix = np.array(dense, dtype=np.float64, copy=True)
    if threshold > 0:
        matrix[np.abs(matrix) < threshold] = 0.0
    rows, cols = np.nonzero(matrix)
    values = matrix[rows, cols]
    indptr = np.zeros(matrix.shape[0] + 1, dtype=np.int64)
    np.add.at(indptr, rows + 1, 1)
    indptr = np.cumsum(indptr)
    return values, cols.astype(np.int64), indptr


def atom_symbol(atomic_number: int) -> str:
    if 0 < atomic_number < len(ELEMENT_SYMBOLS):
        return ELEMENT_SYMBOLS[atomic_number]
    return f"Z{atomic_number}"


def write_ucell_header(handle, lattice_angstrom: np.ndarray, atom_info: np.ndarray) -> None:
    atomic_numbers = atom_info[:, 1].astype(int).tolist()
    frac = atom_info[:, 2:5]
    order: list[int] = []
    for atomic_number in atomic_numbers:
        if atomic_number not in order:
            order.append(atomic_number)

    handle.write(" unknown\n")
    handle.write(" 1.0\n")
    for row in lattice_angstrom:
        handle.write(" " + " ".join(f"{value:.15g}" for value in row) + "\n")
    handle.write(" " + " ".join(atom_symbol(num) for num in order) + "\n")
    handle.write(" " + " ".join(str(atomic_numbers.count(num)) for num in order) + "\n")
    handle.write(" Direct\n")
    for atomic_number in order:
        for atom_idx, z_value in enumerate(atomic_numbers):
            if z_value == atomic_number:
                handle.write(" " + " ".join(f"{value:.15g}" for value in frac[atom_idx]) + "\n")


def load_blocks(npz_path: Path) -> tuple[np.ndarray, np.ndarray, dict[tuple[int, int, int], np.ndarray], int]:
    with np.load(npz_path, allow_pickle=True) as payload:
        lattice = np.asarray(payload["lattice_vectors"], dtype=np.float64).reshape(3, 3) * BOHR_TO_ANGSTROM
        atom_info = np.asarray(payload["atom_info"], dtype=np.float64)
        type_ids = atom_info[:, 0].astype(int).tolist()
        atom_norb = [int(len(payload[f"orbital_info_{type_id}"])) for type_id in type_ids]
        offsets = np.cumsum([0] + atom_norb)
        norb = int(offsets[-1])

        blocks_by_r: dict[tuple[int, int, int], np.ndarray] = defaultdict(lambda: np.zeros((norb, norb), dtype=np.float64))
        for key in payload.files:
            match = MAT_RE.match(key)
            if not match:
                continue
            i, j, rx, ry, rz = (int(v) for v in match.groups())
            block = np.asarray(payload[key], dtype=np.float64)
            expected = (atom_norb[i], atom_norb[j])
            if block.shape != expected:
                raise ValueError(f"{npz_path}: {key} shape {block.shape} != expected {expected}")
            row = slice(offsets[i], offsets[i + 1])
            col = slice(offsets[j], offsets[j + 1])
            blocks_by_r[(rx, ry, rz)][row, col] = block

    return lattice, atom_info, dict(blocks_by_r), norb


def write_abacus_csr(path: Path, lattice: np.ndarray, atom_info: np.ndarray, blocks_by_r: dict[tuple[int, int, int], np.ndarray], norb: int, threshold: float) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    nnz_total = 0
    with path.open("w") as handle:
        handle.write(" --- Ionic Step 1 ---\n")
        handle.write(" # print density matrix in real space DM(R)\n")
        handle.write(" 1 # number of spin directions\n")
        handle.write(" 1 # spin index\n")
        handle.write(f" {norb} # number of localized basis\n")
        handle.write(f" {len(blocks_by_r)} # number of Bravais lattice vector R\n")
        handle.write("\n")
        write_ucell_header(handle, lattice, atom_info)
        handle.write("\n")
        handle.write(" #----------------------------------------------------------------------#\n")
        handle.write(" #                               CSR Format                             #\n")
        handle.write(" # The outer loop corresponds to the number of Bravais lattice vectors. #\n")
        handle.write(" # The first line contains the index of the Bravais lattice vector      #\n")
        handle.write(" # (Rx, Ry, Rz), followed by the number of non-zero elements.           #\n")
        handle.write(" # The subsequent lines consist of three blocks of data, which are      #\n")
        handle.write(" # values, column indices, row pointers.                                #\n")
        handle.write(" #----------------------------------------------------------------------#\n")
        handle.write("\n")

        for r_key in sorted(blocks_by_r):
            values, indices, indptr = dense_to_csr(blocks_by_r[r_key], threshold)
            nnz_total += int(values.size)
            handle.write(f" {r_key[0]} {r_key[1]} {r_key[2]} {values.size}\n")
            handle.write(" # CSR values\n")
            for line in format_values(values, per_line=6, float_values=True):
                handle.write(line + "\n")
            handle.write(" # CSR column indices\n")
            for line in format_values(indices, per_line=16, float_values=False):
                handle.write(line + "\n")
            handle.write(" # CSR row pointers\n")
            for line in format_values(indptr, per_line=16, float_values=False):
                handle.write(line + "\n")
            handle.write("\n")
    return nnz_total


def load_ids(ids_file: Path | None, ids: str) -> list[str]:
    result: list[str] = []
    if ids_file is not None:
        result.extend(line.strip() for line in ids_file.read_text().splitlines() if line.strip())
    if ids:
        result.extend(item.strip() for item in ids.split(",") if item.strip())
    seen: set[str] = set()
    unique: list[str] = []
    for item in result:
        mid = Path(item).stem
        if mid not in seen:
            seen.add(mid)
            unique.append(mid)
    return unique


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", required=True, help="Directory containing <id>/output_HR0.npz")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--ids-file")
    parser.add_argument("--ids", default="")
    parser.add_argument("--threshold", type=float, default=1e-10)
    args = parser.parse_args()

    ids = load_ids(Path(args.ids_file) if args.ids_file else None, args.ids)
    if not ids:
        raise SystemExit("No ids provided")

    source_root = Path(args.source_root)
    out_dir = Path(args.out_dir)
    rows = []
    for material_id in ids:
        npz_path = source_root / material_id / "output_HR0.npz"
        if not npz_path.exists():
            raise FileNotFoundError(npz_path)
        lattice, atom_info, blocks_by_r, norb = load_blocks(npz_path)
        csr_path = out_dir / material_id / "hrs1_nao.csr"
        nnz = write_abacus_csr(csr_path, lattice, atom_info, blocks_by_r, norb, args.threshold)
        rows.append(
            {
                "material_id": material_id,
                "csr_path": str(csr_path),
                "norb": norb,
                "n_r_blocks": len(blocks_by_r),
                "nnz": nnz,
                "threshold": args.threshold,
            }
        )
        print(f"[export_true_abacus_h_csr] {material_id} norb={norb} R={len(blocks_by_r)} nnz={nnz}", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["material_id", "csr_path", "norb", "n_r_blocks", "nnz", "threshold"])
        writer.writeheader()
        writer.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
