#!/usr/bin/env python3
"""Validate ABACUS H(R)/S(R) NPZ spectra against eig_occ.txt.

This is a minimal oracle-decoder falsification test.  It reconstructs dense
H(k) and S(k) from ABACUS atom-pair real-space blocks, solves the generalized
Hermitian eigenproblem, and compares every eigenvalue with ABACUS output at
selected k points.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.linalg import eigh


# Match the custom ABACUS executable that produced the benchmark artifacts
# (source_base/constants.h), rather than using a newer CODATA conversion.
RY_TO_EV = 13.605698
MAT_RE = re.compile(r"^mat_(\d+)_(\d+)_(-?\d+)_(-?\d+)_(-?\d+)$")
EIG_HEADER_RE = re.compile(r"spin=\d+ k-point=(\d+)/(\d+)")


def load_real_space_blocks(path: Path) -> tuple[dict[tuple[int, int, int], np.ndarray], int]:
    with np.load(path, allow_pickle=False) as payload:
        atom_info = np.asarray(payload["atom_info"])
        type_ids = atom_info[:, 0].astype(int).tolist()
        atom_norb = [len(payload[f"orbital_info_{type_id}"]) for type_id in type_ids]
        offsets = np.cumsum([0] + atom_norb)
        norb = int(offsets[-1])

        atom_blocks: dict[tuple[int, int, int, int, int], np.ndarray] = {}
        for key in payload.files:
            match = MAT_RE.match(key)
            if match is None:
                continue
            i, j, rx, ry, rz = (int(value) for value in match.groups())
            block = np.asarray(payload[key], dtype=np.float64)
            expected = (atom_norb[i], atom_norb[j])
            if block.shape != expected:
                raise ValueError(f"{path}: {key} has shape {block.shape}, expected {expected}")
            atom_blocks[(i, j, rx, ry, rz)] = block

    # ABACUS NPZ output may store only one side of an atom-pair Hermitian pair.
    for (i, j, rx, ry, rz), block in list(atom_blocks.items()):
        reverse = (j, i, -rx, -ry, -rz)
        atom_blocks.setdefault(reverse, block.T)

    blocks_by_r: dict[tuple[int, int, int], np.ndarray] = defaultdict(
        lambda: np.zeros((norb, norb), dtype=np.float64)
    )
    for (i, j, rx, ry, rz), block in atom_blocks.items():
        row = slice(offsets[i], offsets[i + 1])
        col = slice(offsets[j], offsets[j + 1])
        blocks_by_r[(rx, ry, rz)][row, col] = block
    return dict(blocks_by_r), norb


def parse_direct_kpoints(path: Path) -> list[np.ndarray]:
    kpoints: list[np.ndarray] = []
    in_direct_table = False
    for line in path.read_text().splitlines():
        if "KPOINTS    DIRECT_X" in line:
            in_direct_table = True
            continue
        if not in_direct_table:
            continue
        fields = line.split()
        if len(fields) < 5 or not fields[0].isdigit():
            if kpoints:
                break
            continue
        expected_index = len(kpoints) + 1
        if int(fields[0]) != expected_index:
            break
        kpoints.append(np.asarray([float(fields[1]), float(fields[2]), float(fields[3])]))
    if not kpoints:
        raise ValueError(f"No direct-coordinate k-point table found in {path}")
    return kpoints


def parse_eigenvalues(path: Path) -> dict[int, np.ndarray]:
    result: dict[int, list[float]] = {}
    current: int | None = None
    for line in path.read_text().splitlines():
        header = EIG_HEADER_RE.search(line)
        if header is not None:
            current = int(header.group(1))
            result[current] = []
            continue
        if current is None:
            continue
        fields = line.split()
        if len(fields) < 3 or not fields[0].isdigit():
            continue
        expected_band = len(result[current]) + 1
        if int(fields[0]) != expected_band:
            continue
        result[current].append(float(fields[1]))
    parsed = {index: np.asarray(values) for index, values in result.items()}
    if not parsed:
        raise ValueError(f"No eigenvalues found in {path}")
    return parsed


def assemble_k(blocks: dict[tuple[int, int, int], np.ndarray], kpoint: np.ndarray) -> np.ndarray:
    matrix = np.zeros_like(next(iter(blocks.values())), dtype=np.complex128)
    for rvec, block in blocks.items():
        phase = np.exp(2j * np.pi * np.dot(kpoint, np.asarray(rvec)))
        matrix += phase * block
    return matrix


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h-npz", type=Path, required=True)
    parser.add_argument("--s-npz", type=Path, required=True)
    parser.add_argument("--kpt-info", type=Path, required=True)
    parser.add_argument("--eig-occ", type=Path, required=True)
    parser.add_argument("--k-indices", default="1,2,11,100,2602")
    parser.add_argument("--threshold-ev", type=float, default=1e-5)
    args = parser.parse_args()

    h_blocks, h_norb = load_real_space_blocks(args.h_npz)
    s_blocks, s_norb = load_real_space_blocks(args.s_npz)
    if h_norb != s_norb:
        raise ValueError(f"H has {h_norb} orbitals but S has {s_norb}")

    kpoints = parse_direct_kpoints(args.kpt_info)
    reference = parse_eigenvalues(args.eig_occ)
    selected = [int(value) for value in args.k_indices.split(",") if value.strip()]

    rows = []
    all_abs_errors: list[np.ndarray] = []
    max_hermitian_residual = 0.0
    min_overlap_eigenvalue = float("inf")
    for index in selected:
        if not 1 <= index <= len(kpoints):
            raise IndexError(f"k index {index} outside 1..{len(kpoints)}")
        if index not in reference:
            raise KeyError(f"k index {index} missing from {args.eig_occ}")
        hk = assemble_k(h_blocks, kpoints[index - 1])
        sk = assemble_k(s_blocks, kpoints[index - 1])
        h_residual = float(np.max(np.abs(hk - hk.conj().T)))
        s_residual = float(np.max(np.abs(sk - sk.conj().T)))
        max_hermitian_residual = max(max_hermitian_residual, h_residual, s_residual)
        hk = 0.5 * (hk + hk.conj().T)
        sk = 0.5 * (sk + sk.conj().T)
        overlap_min = float(np.min(np.linalg.eigvalsh(sk)))
        min_overlap_eigenvalue = min(min_overlap_eigenvalue, overlap_min)
        expected_ev = reference[index]
        calculated_ev = eigh(
            hk,
            sk,
            subset_by_index=(0, expected_ev.size - 1),
            eigvals_only=True,
            check_finite=False,
        ) * RY_TO_EV
        if calculated_ev.shape != expected_ev.shape:
            raise ValueError(
                f"k={index}: calculated {calculated_ev.size} bands, reference has {expected_ev.size}"
            )
        abs_error = np.abs(calculated_ev - expected_ev)
        all_abs_errors.append(abs_error)
        rows.append(
            {
                "k_index": index,
                "direct_k": kpoints[index - 1].tolist(),
                "mae_ev": float(np.mean(abs_error)),
                "max_abs_ev": float(np.max(abs_error)),
                "h_hermitian_residual": h_residual,
                "s_hermitian_residual": s_residual,
                "min_overlap_eigenvalue": overlap_min,
            }
        )

    combined = np.concatenate(all_abs_errors)
    max_abs_ev = float(np.max(combined))
    summary = {
        "status": "PASS" if max_abs_ev <= args.threshold_ev else "FAIL",
        "threshold_ev": args.threshold_ev,
        "norb": h_norb,
        "n_kpoints_available": len(kpoints),
        "n_kpoints_checked": len(rows),
        "n_eigenvalues_checked": int(combined.size),
        "mae_ev": float(np.mean(combined)),
        "p95_abs_ev": float(np.quantile(combined, 0.95)),
        "max_abs_ev": max_abs_ev,
        "max_hermitian_residual": max_hermitian_residual,
        "min_overlap_eigenvalue": min_overlap_eigenvalue,
        "per_kpoint": rows,
    }
    print(json.dumps(summary, indent=2))
    return 0 if summary["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
