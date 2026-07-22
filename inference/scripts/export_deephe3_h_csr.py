#!/usr/bin/env python3
"""Convert DeepH-E3 block HDF5 predictions to ABACUS ``hrs1_nao.csr``.

The conversion is sparse throughout and projects each predicted block pair
onto H(R) = H(-R)^T before writing, including the onsite R=0 blocks.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import h5py
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix


ELEMENT_SYMBOLS = [
    "",
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr",
    "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
    "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
    "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
    "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
    "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm",
    "Md", "No", "Lr",
]

PROGRESS_FIELDS = [
    "material_id",
    "status",
    "norb",
    "input_blocks",
    "output_r_blocks",
    "nnz",
    "missing_reverse_blocks",
    "max_preprojection_mismatch",
    "max_postprojection_mismatch",
    "seconds",
    "error",
]


def load_ids(path: Path) -> list[str]:
    ids: list[str] = []
    seen: set[str] = set()
    for line in path.read_text().splitlines():
        material_id = line.strip()
        if material_id and material_id not in seen:
            seen.add(material_id)
            ids.append(material_id)
    if not ids:
        raise ValueError(f"No structure IDs found in {path}")
    return ids


def orbital_counts(path: Path) -> list[int]:
    counts = []
    for line in path.read_text().splitlines():
        if line.strip():
            counts.append(sum(2 * int(l_value) + 1 for l_value in line.split()))
    if not counts:
        raise ValueError(f"No orbital definitions found in {path}")
    return counts


def reverse_key(key: tuple[int, int, int, int, int]) -> tuple[int, int, int, int, int]:
    rx, ry, rz, atom_i, atom_j = key
    return -rx, -ry, -rz, atom_j, atom_i


def parse_h5_keys(handle: h5py.File) -> dict[tuple[int, int, int, int, int], str]:
    result = {}
    for name in handle.keys():
        raw = json.loads(name)
        if not isinstance(raw, list) or len(raw) != 5:
            raise ValueError(f"Invalid DeepH-E3 block key: {name}")
        key = tuple(int(value) for value in raw)
        if key in result:
            raise ValueError(f"Duplicate block key: {key}")
        result[key] = name
    if not result:
        raise ValueError("Prediction HDF5 contains no blocks")
    return result


def add_sparse_block(
    triplets: dict[tuple[int, int, int], list[tuple[np.ndarray, np.ndarray, np.ndarray]]],
    key: tuple[int, int, int, int, int],
    block: np.ndarray,
    offsets: np.ndarray,
    threshold: float,
) -> None:
    rx, ry, rz, atom_i, atom_j = key
    if atom_i < 1 or atom_j < 1 or atom_i >= len(offsets) or atom_j >= len(offsets):
        raise IndexError(f"Atom index out of range in block key {key}")
    expected = (int(offsets[atom_i] - offsets[atom_i - 1]), int(offsets[atom_j] - offsets[atom_j - 1]))
    if block.shape != expected:
        raise ValueError(f"Block {key} shape {block.shape} != expected {expected}")
    mask = np.abs(block) >= threshold if threshold > 0 else block != 0
    local_rows, local_cols = np.nonzero(mask)
    values = np.asarray(block[local_rows, local_cols], dtype=np.float64)
    rows = local_rows.astype(np.int64) + offsets[atom_i - 1]
    cols = local_cols.astype(np.int64) + offsets[atom_j - 1]
    triplets[(rx, ry, rz)].append((rows, cols, values))


def projected_sparse_blocks(
    prediction_path: Path,
    counts: list[int],
    threshold: float,
) -> tuple[dict[tuple[int, int, int], csr_matrix], dict[str, float | int]]:
    offsets = np.cumsum([0] + counts, dtype=np.int64)
    norb = int(offsets[-1])
    triplets: dict[tuple[int, int, int], list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = defaultdict(list)
    visited: set[tuple[int, int, int, int, int]] = set()
    missing_reverse = 0
    max_preprojection_mismatch = 0.0

    with h5py.File(prediction_path, "r") as handle:
        keys = parse_h5_keys(handle)
        for key in sorted(keys):
            if key in visited:
                continue
            reverse = reverse_key(key)
            block = np.asarray(handle[keys[key]], dtype=np.float64)
            if reverse == key:
                if block.shape[0] != block.shape[1]:
                    raise ValueError(f"Self-reverse block {key} is not square: {block.shape}")
                mismatch = float(np.max(np.abs(block - block.T), initial=0.0))
                projected = 0.5 * (block + block.T)
                add_sparse_block(triplets, key, projected, offsets, threshold)
                visited.add(key)
            elif reverse in keys:
                reverse_block = np.asarray(handle[keys[reverse]], dtype=np.float64)
                if block.shape != reverse_block.T.shape:
                    raise ValueError(
                        f"Reverse block shapes disagree for {key}: {block.shape} vs {reverse_block.shape}"
                    )
                mismatch = float(np.max(np.abs(block - reverse_block.T), initial=0.0))
                projected = 0.5 * (block + reverse_block.T)
                add_sparse_block(triplets, key, projected, offsets, threshold)
                add_sparse_block(triplets, reverse, projected.T, offsets, threshold)
                visited.update((key, reverse))
            else:
                mismatch = 0.0
                missing_reverse += 1
                add_sparse_block(triplets, key, block, offsets, threshold)
                add_sparse_block(triplets, reverse, block.T, offsets, threshold)
                visited.add(key)
            max_preprojection_mismatch = max(max_preprojection_mismatch, mismatch)

    matrices: dict[tuple[int, int, int], csr_matrix] = {}
    for r_key, chunks in triplets.items():
        rows = np.concatenate([chunk[0] for chunk in chunks])
        cols = np.concatenate([chunk[1] for chunk in chunks])
        values = np.concatenate([chunk[2] for chunk in chunks])
        matrix = coo_matrix((values, (rows, cols)), shape=(norb, norb)).tocsr()
        matrix.sum_duplicates()
        matrix.eliminate_zeros()
        matrices[r_key] = matrix

    max_postprojection_mismatch = 0.0
    for r_key, matrix in matrices.items():
        reverse_r = tuple(-value for value in r_key)
        reverse_matrix = matrices.get(reverse_r)
        if reverse_matrix is None:
            raise ValueError(f"Missing projected reverse R block for {r_key}")
        difference = matrix - reverse_matrix.T
        if difference.nnz:
            max_postprojection_mismatch = max(
                max_postprojection_mismatch, float(np.max(np.abs(difference.data)))
            )

    metrics: dict[str, float | int] = {
        "norb": norb,
        "input_blocks": len(visited),
        "output_r_blocks": len(matrices),
        "nnz": sum(matrix.nnz for matrix in matrices.values()),
        "missing_reverse_blocks": missing_reverse,
        "max_preprojection_mismatch": max_preprojection_mismatch,
        "max_postprojection_mismatch": max_postprojection_mismatch,
    }
    return matrices, metrics


def format_values(values: Iterable[float], per_line: int, float_values: bool) -> list[str]:
    lines: list[str] = []
    current: list[str] = []
    for index, value in enumerate(values):
        if index and index % per_line == 0:
            lines.append("".join(current))
            current = []
        current.append(f" {float(value):.8e}" if float_values else f" {int(value)}")
    if current:
        lines.append("".join(current))
    return lines


def atom_symbol(atomic_number: int) -> str:
    if 0 < atomic_number < len(ELEMENT_SYMBOLS):
        return ELEMENT_SYMBOLS[atomic_number]
    return f"Z{atomic_number}"


def write_unit_cell(handle, folder: Path) -> None:
    lattice = np.atleast_2d(np.loadtxt(folder / "lat.dat", dtype=np.float64)).T
    frac = np.atleast_2d(np.loadtxt(folder / "frac_positions.dat", dtype=np.float64)).T
    atomic_numbers = [int(value) for value in (folder / "element.dat").read_text().split()]
    if lattice.shape != (3, 3):
        raise ValueError(f"{folder.name}: lattice shape is {lattice.shape}")
    if frac.shape != (len(atomic_numbers), 3):
        raise ValueError(f"{folder.name}: fractional-coordinate shape is {frac.shape}")

    species_order: list[int] = []
    for atomic_number in atomic_numbers:
        if atomic_number not in species_order:
            species_order.append(atomic_number)

    handle.write(" unknown\n")
    handle.write(" 1.0\n")
    for row in lattice:
        handle.write(" " + " ".join(f"{value:.15g}" for value in row) + "\n")
    handle.write(" " + " ".join(atom_symbol(value) for value in species_order) + "\n")
    handle.write(" " + " ".join(str(atomic_numbers.count(value)) for value in species_order) + "\n")
    handle.write(" Direct\n")
    for atomic_number in species_order:
        for atom_index, value in enumerate(atomic_numbers):
            if value == atomic_number:
                handle.write(" " + " ".join(f"{coordinate:.15g}" for coordinate in frac[atom_index]) + "\n")


def write_csr(path: Path, folder: Path, matrices: dict[tuple[int, int, int], csr_matrix], norb: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.unlink(missing_ok=True)
    with temporary.open("w") as handle:
        handle.write(" --- Ionic Step 1 ---\n")
        handle.write(" # print H matrix in real space H(R)\n")
        handle.write(" 1 # number of spin directions\n")
        handle.write(" 1 # spin index\n")
        handle.write(f" {norb} # number of localized basis\n")
        handle.write(f" {len(matrices)} # number of Bravais lattice vector R\n\n")
        write_unit_cell(handle, folder)
        handle.write("\n")
        handle.write(" #----------------------------------------------------------------------#\n")
        handle.write(" #                               CSR Format                             #\n")
        handle.write(" # The outer loop corresponds to the number of Bravais lattice vectors. #\n")
        handle.write(" # The first line contains the index of the Bravais lattice vector      #\n")
        handle.write(" # (Rx, Ry, Rz), followed by the number of non-zero elements.           #\n")
        handle.write(" # The subsequent lines consist of three blocks of data, which are      #\n")
        handle.write(" # values, column indices, row pointers.                                #\n")
        handle.write(" #----------------------------------------------------------------------#\n\n")
        for r_key in sorted(matrices):
            matrix = matrices[r_key]
            handle.write(f" {r_key[0]} {r_key[1]} {r_key[2]} {matrix.nnz}\n")
            handle.write(" # CSR values\n")
            for line in format_values(matrix.data, per_line=6, float_values=True):
                handle.write(line + "\n")
            handle.write(" # CSR column indices\n")
            for line in format_values(matrix.indices, per_line=16, float_values=False):
                handle.write(line + "\n")
            handle.write(" # CSR row pointers\n")
            for line in format_values(matrix.indptr, per_line=16, float_values=False):
                handle.write(line + "\n")
            handle.write("\n")
    os.replace(temporary, path)


def append_progress(path: Path, row: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=PROGRESS_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
        handle.flush()
        os.fsync(handle.fileno())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids-file", type=Path, required=True)
    parser.add_argument("--prediction-root", type=Path, required=True)
    parser.add_argument("--processed-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--progress-csv", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=1e-10)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    args = parser.parse_args()

    ids = load_ids(args.ids_file)
    completed = 0
    skipped = 0
    errors = 0
    for index, material_id in enumerate(ids, start=1):
        start = time.perf_counter()
        output_path = args.out_dir / material_id / "hrs1_nao.csr"
        if not args.overwrite and output_path.is_file() and output_path.stat().st_size > 0:
            skipped += 1
            print(f"[{index}/{len(ids)}] {material_id}: skip existing", flush=True)
            continue
        row: dict[str, object] = {field: "" for field in PROGRESS_FIELDS}
        row.update(material_id=material_id, status="error")
        try:
            prediction_path = args.prediction_root / material_id / "hamiltonians_pred.h5"
            if not prediction_path.is_file():
                raise FileNotFoundError(prediction_path)
            folder = args.processed_root / material_id
            counts = orbital_counts(folder / "orbital_types.dat")
            matrices, metrics = projected_sparse_blocks(prediction_path, counts, args.threshold)
            write_csr(output_path, folder, matrices, int(metrics["norb"]))
            row.update(status="ok", **metrics, seconds=f"{time.perf_counter() - start:.6f}")
            completed += 1
            print(
                f"[{index}/{len(ids)}] {material_id}: ok norb={metrics['norb']} "
                f"R={metrics['output_r_blocks']} nnz={metrics['nnz']} "
                f"pre_herm={metrics['max_preprojection_mismatch']:.3e}",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001
            errors += 1
            row["seconds"] = f"{time.perf_counter() - start:.6f}"
            row["error"] = f"{type(exc).__name__}: {exc}"
            print(
                f"[{index}/{len(ids)}] {material_id}: ERROR {row['error']}",
                file=sys.stderr,
                flush=True,
            )
            traceback.print_exc()
            if not args.continue_on_error:
                append_progress(args.progress_csv, row)
                raise
        append_progress(args.progress_csv, row)

    print(
        json.dumps(
            {
                "event": "finished",
                "samples": len(ids),
                "completed": completed,
                "skipped": skipped,
                "errors": errors,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 2 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
