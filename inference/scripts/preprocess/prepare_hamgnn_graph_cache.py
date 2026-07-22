#!/usr/bin/env python3
"""Create HamGNN2-ready PyG graph caches from the matrix dataset.

The output is a directory of per-material `.pt` files plus train/val/test file
lists. HamGNN2 already supports this format through `PTGraphDataset`.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch_geometric.data import Data


NAO_MAX = 40
L_SLOT_GROUPS = {
    0: [[0], [1], [2], [3]],
    1: [[4, 5, 6], [7, 8, 9], [10, 11, 12], [13, 14, 15]],
    2: [[16, 17, 18, 19, 20], [21, 22, 23, 24, 25]],
    3: [[26, 27, 28, 29, 30, 31, 32], [33, 34, 35, 36, 37, 38, 39]],
}


def load_split(path: Path) -> dict[str, list[str]]:
    split = json.loads(path.read_text())
    return {
        "train": split["train"],
        "val": split["validation"],
        "test": split["test"],
    }


def material_id(name: str) -> str:
    return name[:-7] if name.endswith(".tar.gz") else Path(name).stem


def read_npz(path: Path) -> dict[tuple[int, int, int, int, int], np.ndarray]:
    result: dict[tuple[int, int, int, int, int], np.ndarray] = {}
    with np.load(path, allow_pickle=False) as z:
        for key in z.files:
            parsed = tuple(json.loads(key))
            if len(parsed) != 5:
                continue
            result[parsed] = z[key]
    return result


def read_orbital_types(path: Path) -> list[list[int]]:
    rows: list[list[int]] = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append([int(item) for item in line.split()])
    return rows


def basis_indices_from_l_list(l_list: list[int]) -> list[int]:
    used = {l: 0 for l in L_SLOT_GROUPS}
    indices: list[int] = []
    for l_value in l_list:
        if l_value not in L_SLOT_GROUPS:
            raise ValueError(f"Unsupported angular momentum l={l_value}")
        slot_idx = used[l_value]
        if slot_idx >= len(L_SLOT_GROUPS[l_value]):
            raise ValueError(f"Too many zeta groups for l={l_value}: {l_list}")
        indices.extend(L_SLOT_GROUPS[l_value][slot_idx])
        used[l_value] += 1
    return indices


def sample_basis_indices(sample_dir: Path) -> list[list[int]]:
    return [basis_indices_from_l_list(row) for row in read_orbital_types(sample_dir / "orbital_types.dat")]


def pack_block(block: np.ndarray, idx_i: list[int], idx_j: list[int], context: str) -> np.ndarray:
    idx_i_array = np.asarray(idx_i, dtype=int)
    idx_j_array = np.asarray(idx_j, dtype=int)
    expected = (len(idx_i), len(idx_j))
    if block.shape != expected:
        raise ValueError(f"Block shape {block.shape} does not match basis {expected} for {context}")
    packed = np.zeros((NAO_MAX, NAO_MAX), dtype=np.float32)
    packed[np.ix_(idx_i_array, idx_j_array)] = block.astype(np.float32, copy=False)
    return packed.reshape(-1)


def inverse_edge_indices(edge_keys: list[tuple[int, int, int, int, int]]) -> tuple[np.ndarray, int]:
    lookup = {}
    for idx, (rx, ry, rz, i, j) in enumerate(edge_keys):
        lookup[(rx, ry, rz, i, j)] = idx
    inv = np.full(len(edge_keys), -1, dtype=np.int64)
    for idx, (rx, ry, rz, i, j) in enumerate(edge_keys):
        inv[idx] = lookup.get((-rx, -ry, -rz, j, i), -1)
    missing = int(np.sum(inv < 0))
    if missing:
        inv[inv < 0] = np.arange(len(edge_keys), dtype=np.int64)[inv < 0]
    return inv, missing


def collect_basis_def(matrix_root: Path, sample_names: list[str]) -> dict[int, list[int]]:
    basis_by_element: dict[int, list[int]] = {}
    for sample_name in sample_names:
        sample_dir = matrix_root / material_id(sample_name)
        z = np.atleast_1d(np.loadtxt(sample_dir / "element.dat", dtype=np.int64))
        atom_basis = sample_basis_indices(sample_dir)
        if len(z) != len(atom_basis):
            raise ValueError(f"{sample_dir}: element/orbital_types length mismatch")
        for atomic_number, basis_indices in zip(z.tolist(), atom_basis):
            old = basis_by_element.get(int(atomic_number))
            if old is None:
                basis_by_element[int(atomic_number)] = basis_indices
            elif old != basis_indices:
                raise ValueError(
                    f"Inconsistent basis for Z={int(atomic_number)}: {old} vs {basis_indices} in {sample_dir}"
                )
    return basis_by_element


def convert_one(args: tuple[str, Path, Path, str, bool]) -> dict[str, Any]:
    sample_name, matrix_root, out_dir, target, require_inverse_edges = args
    mid = material_id(sample_name)
    sample_dir = matrix_root / mid
    out_path = out_dir / f"{mid}.pt"
    row: dict[str, Any] = {"material_id": mid, "pt": str(out_path), "ok": False, "error": ""}
    try:
        info = json.loads((sample_dir / "info.json").read_text())
        z = np.loadtxt(sample_dir / "element.dat", dtype=np.int64)
        z = np.atleast_1d(z)
        pos = np.loadtxt(sample_dir / "site_positions.dat", dtype=np.float32).T
        cell = np.loadtxt(sample_dir / "lat.dat", dtype=np.float32).T
        atom_basis = sample_basis_indices(sample_dir)
        if len(atom_basis) != len(z):
            raise ValueError("element.dat and orbital_types.dat have different atom counts")

        matrix_name = "rh.npz" if target == "h" else "rdm.npz"
        matrix_blocks = read_npz(sample_dir / matrix_name)
        overlap_blocks = read_npz(sample_dir / "rs.npz")

        onsite_h: list[np.ndarray] = []
        onsite_s: list[np.ndarray] = []
        edge_keys: list[tuple[int, int, int, int, int]] = []
        offsite_h: list[np.ndarray] = []
        offsite_s: list[np.ndarray] = []

        for atom_idx, atomic_number in enumerate(z, start=1):
            key = (0, 0, 0, atom_idx, atom_idx)
            if key not in matrix_blocks:
                raise KeyError(f"Missing onsite matrix block {key}")
            idx = atom_basis[atom_idx - 1]
            onsite_h.append(pack_block(matrix_blocks[key], idx, idx, f"onsite Z={int(atomic_number)} atom={atom_idx}"))
            onsite_s.append(
                pack_block(
                    overlap_blocks.get(key, np.eye(len(idx), dtype=np.float32)),
                    idx,
                    idx,
                    f"onsite overlap Z={int(atomic_number)} atom={atom_idx}",
                )
            )

        for key in sorted(matrix_blocks):
            rx, ry, rz, i, j = key
            if (rx, ry, rz) == (0, 0, 0) and i == j:
                continue
            z_i = int(z[i - 1])
            z_j = int(z[j - 1])
            idx_i = atom_basis[i - 1]
            idx_j = atom_basis[j - 1]
            edge_keys.append(key)
            offsite_h.append(pack_block(matrix_blocks[key], idx_i, idx_j, f"edge {key} Z={z_i},{z_j}"))
            if key in overlap_blocks:
                offsite_s.append(pack_block(overlap_blocks[key], idx_i, idx_j, f"overlap edge {key} Z={z_i},{z_j}"))
            else:
                offsite_s.append(np.zeros((NAO_MAX * NAO_MAX,), dtype=np.float32))

        if not edge_keys:
            raise ValueError("No offsite edges found")

        inv, inverse_missing = inverse_edge_indices(edge_keys)
        if require_inverse_edges and inverse_missing:
            raise ValueError(f"Missing {inverse_missing} inverse edges; rebuild matrix data with --symmetrize-matrices")
        edge_index = np.asarray([[i - 1 for _, _, _, i, _ in edge_keys], [j - 1 for _, _, _, _, j in edge_keys]], dtype=np.int64)
        cell_shift = np.asarray([[rx, ry, rz] for rx, ry, rz, _, _ in edge_keys], dtype=np.int64)
        # HamGNN2 computes edge vectors as pos[dst] + nbr_shift - pos[src].
        # Therefore nbr_shift stores only the periodic translation vector.
        nbr_shift = cell_shift.astype(np.float32) @ cell

        hamiltonian = np.concatenate([np.stack(onsite_h), np.stack(offsite_h)], axis=0)
        overlap = np.concatenate([np.stack(onsite_s), np.stack(offsite_s)], axis=0)

        # Electron count Ne = Tr(P S). In a real-space non-orthogonal basis with
        # S Hermitian (S_ji(-R) = S_ij(R)^T), the trace reduces to the Frobenius
        # inner product summed over all blocks. Only physically meaningful when
        # `hamiltonian` holds the density matrix (target == "dm"); harmless for H.
        n_electrons = float(np.sum(hamiltonian * overlap))

        data = Data(
            material_id=mid,
            z=torch.as_tensor(z, dtype=torch.long),
            cell=torch.as_tensor(cell[None, :, :], dtype=torch.float32),
            pos=torch.as_tensor(pos, dtype=torch.float32),
            node_counts=torch.LongTensor([len(z)]),
            edge_index=torch.as_tensor(edge_index, dtype=torch.long),
            inv_edge_idx=torch.as_tensor(inv, dtype=torch.long),
            nbr_shift=torch.as_tensor(nbr_shift, dtype=torch.float32),
            cell_shift=torch.as_tensor(cell_shift, dtype=torch.long),
            hamiltonian=torch.as_tensor(hamiltonian, dtype=torch.float32),
            overlap=torch.as_tensor(overlap, dtype=torch.float32),
            Hon=torch.as_tensor(np.stack(onsite_h), dtype=torch.float32),
            Hoff=torch.as_tensor(np.stack(offsite_h), dtype=torch.float32),
            Hon0=torch.zeros((len(onsite_h), NAO_MAX * NAO_MAX), dtype=torch.float32),
            Hoff0=torch.zeros((len(offsite_h), NAO_MAX * NAO_MAX), dtype=torch.float32),
            Son=torch.as_tensor(np.stack(onsite_s), dtype=torch.float32),
            Soff=torch.as_tensor(np.stack(offsite_s), dtype=torch.float32),
            n_electrons=torch.tensor([n_electrons], dtype=torch.float32),
            total_energy=torch.zeros(1, dtype=torch.float32),
        )
        torch.save(data, out_path)
        row.update(
            ok=True,
            nsites=int(info["nsites"]),
            edges=len(edge_keys),
            inverse_missing=inverse_missing,
            hamiltonian_shape=list(hamiltonian.shape),
            target=target,
        )
    except Exception as exc:  # noqa: BLE001
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--matrix-root", default="data/processed/matrix_dataset")
    parser.add_argument("--split", default="data/processed/qa/split_800_100_100.json")
    parser.add_argument("--out-dir", default="data/processed/hamgnn_h_graph")
    parser.add_argument("--target", choices=["h", "dm"], default="h")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--require-inverse-edges",
        action="store_true",
        help="Fail a sample if any offsite edge lacks its (j,i,-R) inverse.",
    )
    args = parser.parse_args()

    matrix_root = Path(args.matrix_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    split = load_split(Path(args.split))
    all_samples: list[str] = []
    for split_name, samples in split.items():
        if args.limit is not None:
            samples = samples[: args.limit]
        all_samples.extend(samples)
        (out_dir / f"{split_name}.txt").write_text("\n".join(f"{material_id(s)}.pt" for s in samples) + "\n")

    basis_def = collect_basis_def(matrix_root, all_samples)
    (out_dir / "basis_def_override.json").write_text(
        json.dumps(
            {
                "nao_max": NAO_MAX,
                "basis_def": {str(key): value for key, value in sorted(basis_def.items())},
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )

    tasks = [(sample, matrix_root, out_dir, args.target, args.require_inverse_edges) for sample in all_samples]
    if args.workers <= 1:
        rows = [convert_one(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            rows = list(executor.map(convert_one, tasks))

    manifest = out_dir / "manifest.csv"
    fieldnames = sorted({k for row in rows for k in row})
    with manifest.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "total": len(rows),
        "ok": sum(bool(row["ok"]) for row in rows),
        "failed": sum(not bool(row["ok"]) for row in rows),
        "target": args.target,
        "out_dir": str(out_dir),
        "basis_def_override": str(out_dir / "basis_def_override.json"),
        "inverse_missing": sum(int(row.get("inverse_missing", 0) or 0) for row in rows if row.get("ok")),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
