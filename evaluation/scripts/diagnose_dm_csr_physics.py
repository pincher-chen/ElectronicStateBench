#!/usr/bin/env python3
"""Diagnose DM CSR against true DM and graph overlap constraints."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import csr_matrix

NAO_MAX = 40
R_RE = re.compile(r"^\s*(-?\d+)\s+(-?\d+)\s+(-?\d+)\s+(\d+)\s*$")


def load_basis(path: Path) -> dict[int, list[int]]:
    payload = json.loads(path.read_text())
    raw = payload.get("basis_def", payload)
    return {int(k): [int(x) for x in v] for k, v in raw.items()}


def parse_csr(path: Path) -> tuple[int, dict[tuple[int, int, int], csr_matrix]]:
    lines = path.read_text(errors="ignore").splitlines()
    norb = None
    for line in lines[:40]:
        if "number of localized basis" in line:
            norb = int(line.split()[0])
            break
    if norb is None:
        raise ValueError(f"Cannot find norb in {path}")

    mats: dict[tuple[int, int, int], csr_matrix] = {}
    i = 0
    while i < len(lines):
        match = R_RE.match(lines[i])
        if not match:
            i += 1
            continue
        r_key = tuple(int(v) for v in match.group(1, 2, 3))
        j = i + 1
        while j < len(lines) and not lines[j].strip():
            j += 1
        if j >= len(lines) or not lines[j].lstrip().startswith("# CSR values"):
            i += 1
            continue
        j += 1
        values = []
        while j < len(lines) and not lines[j].lstrip().startswith("# CSR column indices"):
            if lines[j].strip():
                values.extend(float(x) for x in lines[j].split())
            j += 1
        j += 1
        indices = []
        while j < len(lines) and not lines[j].lstrip().startswith("# CSR row pointers"):
            if lines[j].strip():
                indices.extend(int(x) for x in lines[j].split())
            j += 1
        j += 1
        indptr = []
        while j < len(lines):
            text = lines[j].strip()
            if not text:
                j += 1
                break
            if R_RE.match(lines[j]):
                break
            indptr.extend(int(x) for x in text.split())
            j += 1
        mats[r_key] = csr_matrix(
            (np.asarray(values), np.asarray(indices), np.asarray(indptr)),
            shape=(norb, norb),
        )
        i = j
    return norb, mats


def load_graph(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def graph_overlap_blocks(
    graph,
    basis: dict[int, list[int]],
) -> tuple[int, dict[tuple[int, int, int], csr_matrix], np.ndarray]:
    z = graph.z.cpu().numpy().astype(int).tolist()
    atom_basis = [basis[int(atomic_number)] for atomic_number in z]
    atom_norb = [len(items) for items in atom_basis]
    offsets = np.cumsum([0] + atom_norb)
    norb = int(offsets[-1])

    blocks: dict[tuple[int, int, int], np.ndarray] = {}

    def get_block(key: tuple[int, int, int]) -> np.ndarray:
        if key not in blocks:
            blocks[key] = np.zeros((norb, norb), dtype=np.float64)
        return blocks[key]

    overlap = graph.overlap.cpu().numpy().reshape(-1, NAO_MAX, NAO_MAX)
    natoms = len(z)
    for atom_idx, basis_idx in enumerate(atom_basis):
        row = slice(offsets[atom_idx], offsets[atom_idx + 1])
        block = overlap[atom_idx][np.ix_(basis_idx, basis_idx)]
        get_block((0, 0, 0))[row, row] = block

    edge_index = graph.edge_index.cpu().numpy().astype(int)
    cell_shift = graph.cell_shift.cpu().numpy().astype(int)
    for edge_idx in range(edge_index.shape[1]):
        src = int(edge_index[0, edge_idx])
        dst = int(edge_index[1, edge_idx])
        key = tuple(int(v) for v in cell_shift[edge_idx])
        row = slice(offsets[src], offsets[src + 1])
        col = slice(offsets[dst], offsets[dst + 1])
        idx_i = atom_basis[src]
        idx_j = atom_basis[dst]
        get_block(key)[row, col] = overlap[natoms + edge_idx][np.ix_(idx_i, idx_j)]

    return norb, {key: csr_matrix(value) for key, value in blocks.items()}, offsets


def trace_ps(dm: dict[tuple[int, int, int], csr_matrix], overlap: dict[tuple[int, int, int], csr_matrix]) -> float:
    total = 0.0
    for key, s_block in overlap.items():
        p_block = dm.get(key)
        if p_block is not None:
            total += float(p_block.multiply(s_block).sum())
    return total


def onsite_idempotency(
    dm: dict[tuple[int, int, int], csr_matrix],
    overlap: dict[tuple[int, int, int], csr_matrix],
    offsets: np.ndarray,
) -> dict[str, float]:
    shape = next(iter(overlap.values())).shape
    p0 = dm.get((0, 0, 0), csr_matrix(shape)).toarray()
    s0 = overlap.get((0, 0, 0), csr_matrix(shape)).toarray()
    values = []
    for atom_idx in range(len(offsets) - 1):
        sl = slice(offsets[atom_idx], offsets[atom_idx + 1])
        p = p0[sl, sl]
        s = s0[sl, sl]
        values.append(float(np.mean(np.abs(p @ s @ p - p))))
    arr = np.asarray(values)
    return {"mean": float(arr.mean()), "p95": float(np.quantile(arr, 0.95)), "max": float(arr.max())}


def top_r_errors(
    pred: dict[tuple[int, int, int], csr_matrix],
    true: dict[tuple[int, int, int], csr_matrix],
) -> list[tuple[float, float, int, tuple[int, int, int]]]:
    shape = next(iter(true.values())).shape
    rows = []
    for key in sorted(set(pred) | set(true)):
        diff = pred.get(key, csr_matrix(shape)) - true.get(key, csr_matrix(shape))
        sum_abs = float(np.abs(diff).sum())
        mean_abs_nonzero = float(np.mean(np.abs(diff.data))) if diff.nnz else 0.0
        rows.append((mean_abs_nonzero, sum_abs, int(diff.nnz), key))
    return sorted(rows, reverse=True)[:10]


def diag_stats(dm: dict[tuple[int, int, int], csr_matrix]) -> tuple[float, float, float, float]:
    diag = dm[(0, 0, 0)].diagonal()
    return float(diag.sum()), float(np.abs(diag).sum()), float(diag.min()), float(diag.max())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph-dir", required=True)
    parser.add_argument("--basis-def", required=True)
    parser.add_argument("--true-root", required=True)
    parser.add_argument("--old-root", required=True)
    parser.add_argument("--new-root", required=True)
    parser.add_argument("--ids", nargs="+", required=True)
    args = parser.parse_args()

    graph_dir = Path(args.graph_dir)
    basis = load_basis(Path(args.basis_def))
    roots = {
        "true": Path(args.true_root),
        "old": Path(args.old_root),
        "new": Path(args.new_root),
    }

    for material_id in args.ids:
        print(f"\n### {material_id}")
        graph = load_graph(graph_dir / f"{material_id}.pt")
        target_ne = float(graph.n_electrons.sum()) if hasattr(graph, "n_electrons") else float("nan")
        print(f"graph_target_trace_PS {target_ne:.12g}")
        _, overlap, offsets = graph_overlap_blocks(graph, basis)

        parsed = {}
        for name, root in roots.items():
            norb, dm = parse_csr(root / material_id / "dmrs1_nao.csr")
            parsed[name] = dm
            tr = trace_ps(dm, overlap)
            diag_sum, diag_abs_sum, diag_min, diag_max = diag_stats(dm)
            idem = onsite_idempotency(dm, overlap, offsets)
            print(
                f"{name} norb={norb} trace_PS={tr:.12g} "
                f"trace_err={tr - target_ne:.12g} "
                f"diag_sum={diag_sum:.12g} diag_abs_sum={diag_abs_sum:.12g} "
                f"diag_min={diag_min:.6g} diag_max={diag_max:.6g} "
                f"onsite_idem_mean={idem['mean']:.6g} "
                f"onsite_idem_p95={idem['p95']:.6g} "
                f"onsite_idem_max={idem['max']:.6g}"
            )

        for name in ("old", "new"):
            print(f"\n{name} minus true top R-block errors: mean_abs_nonzero sum_abs nnz R")
            for mean_abs, sum_abs, nnz, key in top_r_errors(parsed[name], parsed["true"]):
                print(f"  {mean_abs:.8g} {sum_abs:.8g} {nnz} {key}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
