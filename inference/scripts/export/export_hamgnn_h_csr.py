#!/usr/bin/env python3
"""Export HamGNN matrix predictions as ABACUS CSR initializers.

ABACUS `init_chg=hr` reads `hrs1_nao.csr` from `read_file_dir` for spin-1
calculations; `init_chg=dm` reads `dmrs1_nao.csr`. This script converts
HamGNN's packed `(n_atoms+n_edges, 40*40)` prediction format back into
ABACUS-style real-space sparse CSR blocks.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from scipy.sparse import csr_matrix
from torch_geometric.loader import DataLoader


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


ROOT = _repo_root()
THIRD_PARTY = ROOT / "third_party"
if str(THIRD_PARTY) not in sys.path:
    sys.path.insert(0, str(THIRD_PARTY))

from hamgnn2.config.config_parsing import load_config  # noqa: E402
from hamgnn2.main import build_hamgnn_model, load_or_create_model  # noqa: E402


NAO_MAX = 40
CSR_R_RE = re.compile(r"^\s*(-?\d+)\s+(-?\d+)\s+(-?\d+)\s+(\d+)\s*$")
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


def load_ids(path: Path | None, ids: str) -> list[str]:
    result: list[str] = []
    if path is not None:
        result.extend(line.strip() for line in path.read_text().splitlines() if line.strip())
    if ids:
        result.extend(item.strip() for item in ids.split(",") if item.strip())
    seen: set[str] = set()
    unique = []
    for item in result:
        mid = Path(item).stem
        if mid not in seen:
            seen.add(mid)
            unique.append(mid)
    return unique


def torch_load_graph(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def attach_reference_sidecar(graph, material_id: str, config) -> str:
    """Attach a residual-model reference matrix before the forward pass.

    The standalone DM-delta graph cache deliberately stores zero-valued
    ``Hon0``/``Hoff0`` placeholders to avoid duplicating the D1 matrices in
    every graph file.  Its training DataModule attaches the D1 sidecar at load
    time.  Standalone CSR export bypasses that DataModule, so it must perform
    the same attachment explicitly; otherwise ``add_H0`` adds zeros and the
    exported matrix is only the learned residual.
    """
    sidecar_root = str(getattr(config.dataset_params, "reference_sidecar_path", "") or "")
    if not sidecar_root:
        return ""
    sidecar_path = Path(sidecar_root) / f"{material_id}.pt"
    if not sidecar_path.is_file():
        raise FileNotFoundError(f"{material_id}: missing residual reference sidecar {sidecar_path}")
    try:
        sidecar = torch.load(sidecar_path, map_location="cpu", weights_only=False)
    except TypeError:
        sidecar = torch.load(sidecar_path, map_location="cpu")
    for key in ("Hon0", "Hoff0"):
        if key not in sidecar:
            raise KeyError(f"{sidecar_path}: missing {key}")
    natoms = int(graph.z.numel())
    nedges = int(graph.edge_index.shape[1])
    expected = {"Hon0": (natoms, NAO_MAX * NAO_MAX), "Hoff0": (nedges, NAO_MAX * NAO_MAX)}
    for key, shape in expected.items():
        tensor = sidecar[key]
        if tuple(tensor.shape) != shape:
            raise ValueError(f"{sidecar_path}: {key} shape {tuple(tensor.shape)} != {shape}")
        setattr(graph, key, tensor.to(dtype=graph.hamiltonian.dtype))
    return str(sidecar_path)


def load_basis_def(path: Path) -> dict[int, list[int]]:
    payload = json.loads(path.read_text())
    raw = payload.get("basis_def", payload)
    return {int(key): [int(v) for v in values] for key, values in raw.items()}


def load_reference_r_keys(path: Path) -> set[tuple[int, int, int]]:
    """Read the R-block set from an existing ABACUS CSR file."""
    lines = path.read_text(errors="ignore").splitlines()
    start = 0
    for idx, line in enumerate(lines):
        if "CSR Format" in line:
            start = idx
            break
    keys: set[tuple[int, int, int]] = set()
    for idx in range(start, len(lines)):
        match = CSR_R_RE.match(lines[idx])
        if match:
            next_nonempty = ""
            for follow in lines[idx + 1 :]:
                if follow.strip():
                    next_nonempty = follow.lstrip()
                    break
            if next_nonempty.startswith("# CSR values"):
                keys.add(tuple(int(v) for v in match.group(1, 2, 3)))
    return keys


def _format_values(values: Iterable[float], per_line: int, fmt: str = "{:.8e}") -> list[str]:
    lines = []
    current = []
    for idx, value in enumerate(values):
        if idx > 0 and idx % per_line == 0:
            lines.append("".join(current))
            current = []
        current.append(" " + (fmt.format(float(value)) if fmt else str(int(value))))
    if current:
        lines.append("".join(current))
    return lines


def _write_ucell_header(handle, data) -> None:
    z = data.z.detach().cpu().numpy().astype(int).tolist()
    cell = data.cell.detach().cpu().numpy()[0]
    pos = data.pos.detach().cpu().numpy()
    try:
        frac = pos @ np.linalg.inv(cell)
    except np.linalg.LinAlgError:
        frac = np.zeros_like(pos)

    order: list[int] = []
    for atomic_number in z:
        if atomic_number not in order:
            order.append(atomic_number)

    handle.write(" unknown\n")
    handle.write(" 1.0\n")
    for row in cell:
        handle.write(" " + " ".join(f"{value:.15g}" for value in row) + "\n")
    handle.write(" " + " ".join(ELEMENT_SYMBOLS[num] if num < len(ELEMENT_SYMBOLS) else f"Z{num}" for num in order) + "\n")
    handle.write(" " + " ".join(str(z.count(num)) for num in order) + "\n")
    handle.write(" Direct\n")
    for atomic_number in order:
        for atom_idx, z_value in enumerate(z):
            if z_value == atomic_number:
                handle.write(" " + " ".join(f"{value:.15g}" for value in frac[atom_idx]) + "\n")


def write_abacus_csr(
    path: Path,
    data,
    blocks_by_r: dict[tuple[int, int, int], np.ndarray],
    norb: int,
    threshold: float,
    matrix_label: str,
) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    nnz_total = 0
    with path.open("w") as handle:
        handle.write(" --- Ionic Step 1 ---\n")
        handle.write(f" # print {matrix_label} matrix in real space {matrix_label}(R)\n")
        handle.write(" 1 # number of spin directions\n")
        handle.write(" 1 # spin index\n")
        handle.write(f" {norb} # number of localized basis\n")
        handle.write(f" {len(blocks_by_r)} # number of Bravais lattice vector R\n")
        handle.write("\n")
        _write_ucell_header(handle, data)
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
            dense = np.asarray(blocks_by_r[r_key], dtype=np.float64)
            if threshold > 0:
                dense[np.abs(dense) < threshold] = 0.0
            mat = csr_matrix(dense)
            mat.eliminate_zeros()
            nnz_total += int(mat.nnz)
            handle.write(f" {r_key[0]} {r_key[1]} {r_key[2]} {mat.nnz}\n")
            handle.write(" # CSR values\n")
            for line in _format_values(mat.data, per_line=6, fmt="{:.8e}"):
                handle.write(line + "\n")
            handle.write(" # CSR column indices\n")
            for line in _format_values(mat.indices, per_line=16, fmt=""):
                handle.write(line + "\n")
            handle.write(" # CSR row pointers\n")
            for line in _format_values(mat.indptr, per_line=16, fmt=""):
                handle.write(line + "\n")
            handle.write("\n")
    return nnz_total


def complete_hermitian_blocks(
    blocks_by_r: dict[tuple[int, int, int], np.ndarray],
    fill_threshold: float = 1e-14,
) -> dict[tuple[int, int, int], np.ndarray]:
    """Fill missing M(R) entries from M(-R)^T without overwriting present values."""
    all_keys = set(blocks_by_r)
    all_keys.update((-rx, -ry, -rz) for rx, ry, rz in blocks_by_r)
    completed: dict[tuple[int, int, int], np.ndarray] = {}
    sample = next(iter(blocks_by_r.values()))
    for key in sorted(all_keys):
        matrix = np.array(blocks_by_r.get(key, np.zeros_like(sample)), dtype=np.float64, copy=True)
        reverse = blocks_by_r.get(tuple(-v for v in key))
        if reverse is not None:
            candidate = np.asarray(reverse, dtype=np.float64).T
            mask = (np.abs(matrix) <= fill_threshold) & (np.abs(candidate) > fill_threshold)
            matrix[mask] = candidate[mask]
        completed[key] = matrix
    return completed


def build_blocks(
    data,
    prediction: torch.Tensor,
    basis_def: dict[int, list[int]],
    *,
    complete_hermitian: bool = True,
) -> tuple[dict[tuple[int, int, int], np.ndarray], int]:
    z = data.z.detach().cpu().numpy().astype(int).tolist()
    atom_basis = []
    for atomic_number in z:
        if atomic_number not in basis_def:
            raise KeyError(f"Missing basis definition for Z={atomic_number}")
        atom_basis.append(basis_def[atomic_number])

    atom_norb = [len(items) for items in atom_basis]
    offsets = np.cumsum([0] + atom_norb)
    norb = int(offsets[-1])
    blocks_by_r: dict[tuple[int, int, int], np.ndarray] = defaultdict(lambda: np.zeros((norb, norb), dtype=np.float64))

    pred = prediction.detach().cpu().numpy().reshape(-1, NAO_MAX, NAO_MAX)
    natoms = len(z)
    if pred.shape[0] < natoms:
        raise ValueError(f"Prediction has {pred.shape[0]} blocks, but sample has {natoms} atoms")

    for atom_idx, basis_idx in enumerate(atom_basis):
        row = slice(offsets[atom_idx], offsets[atom_idx + 1])
        block = pred[atom_idx][np.ix_(basis_idx, basis_idx)]
        blocks_by_r[(0, 0, 0)][row, row] = block

    edge_index = data.edge_index.detach().cpu().numpy().astype(int)
    cell_shift = data.cell_shift.detach().cpu().numpy().astype(int)
    nedges = int(edge_index.shape[1])
    if pred.shape[0] != natoms + nedges:
        raise ValueError(f"Prediction blocks={pred.shape[0]} but natoms+nedges={natoms + nedges}")

    for edge_idx in range(nedges):
        src = int(edge_index[0, edge_idx])
        dst = int(edge_index[1, edge_idx])
        r_key = tuple(int(v) for v in cell_shift[edge_idx].tolist())
        row = slice(offsets[src], offsets[src + 1])
        col = slice(offsets[dst], offsets[dst + 1])
        block_idx = natoms + edge_idx
        block = pred[block_idx][np.ix_(atom_basis[src], atom_basis[dst])]
        blocks_by_r[r_key][row, col] = block

    blocks = dict(blocks_by_r)
    if complete_hermitian:
        blocks = complete_hermitian_blocks(blocks)
    return blocks, norb


def mae(prediction: torch.Tensor, target: torch.Tensor) -> float:
    return float((prediction.detach().cpu() - target.detach().cpu()).abs().mean())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--graph-dir", required=True)
    parser.add_argument("--basis-def", required=True)
    parser.add_argument("--ids-file")
    parser.add_argument("--ids", default="")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--csr-name", default="hrs1_nao.csr")
    parser.add_argument(
        "--matrix-label",
        choices=["H", "DM"],
        default="H",
        help="Label written in the ABACUS CSR header.",
    )
    parser.add_argument("--source", choices=["prediction", "target"], default="prediction")
    parser.add_argument("--threshold", type=float, default=1e-10)
    parser.add_argument(
        "--no-complete-hermitian",
        action="store_true",
        help="Do not add missing M(-R)^T blocks when exporting.",
    )
    parser.add_argument(
        "--reference-csr-root",
        default="",
        help="Optional root containing <id>/<csr-name>; exported R blocks are filtered to this CSR's R set.",
    )
    args = parser.parse_args()

    ids = load_ids(Path(args.ids_file) if args.ids_file else None, args.ids)
    if not ids:
        raise SystemExit("No sample ids provided")

    graph_dir = Path(args.graph_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    basis_def = load_basis_def(Path(args.basis_def))

    config = load_config(args.config)
    config.setup.stage = "test"
    config.setup.num_gpus = 1
    config.setup.accelerator = None
    config.setup.resume = False
    config.setup.load_from_checkpoint = True
    if args.source == "prediction" and not args.checkpoint:
        raise SystemExit("--checkpoint is required when --source=prediction")
    if args.checkpoint:
        config.setup.checkpoint_path = args.checkpoint
    config.dataset_params.batch_size = 1
    config.dataset_params.val_batch_size = 1
    config.dataset_params.test_batch_size = 1

    dtype = torch.float32 if int(config.setup.precision) == 32 else torch.float64
    torch.set_default_dtype(dtype)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = None
    if args.source == "prediction":
        representation, output_module, post_processing = build_hamgnn_model(config)
        representation.to(dtype)
        output_module.to(dtype)
        model = load_or_create_model(
            config,
            representation,
            output_module,
            post_processing,
            config.losses_metrics.losses,
            config.losses_metrics.metrics,
        )
        model.eval()
        model.to(device)

    rows = []
    reference_sidecars = []
    with torch.inference_mode():
        for mid in ids:
            path = graph_dir / f"{mid}.pt"
            if not path.exists():
                raise FileNotFoundError(path)
            graph = torch_load_graph(path)
            sidecar_path = attach_reference_sidecar(graph, mid, config)
            if sidecar_path:
                reference_sidecars.append(sidecar_path)
            batch = next(iter(DataLoader([graph], batch_size=1, shuffle=False)))
            material_id = str(batch.material_id[0] if isinstance(batch.material_id, list) else batch.material_id)
            batch = batch.to(device)
            if args.source == "prediction":
                predictions = model(batch)
                pred = predictions["hamiltonian"]
            else:
                pred = batch.hamiltonian
            sample_mae = mae(pred, batch.hamiltonian)
            blocks_by_r, norb = build_blocks(
                batch,
                pred,
                basis_def,
                complete_hermitian=not args.no_complete_hermitian,
            )
            if args.reference_csr_root:
                reference_path = Path(args.reference_csr_root) / material_id / args.csr_name
                if not reference_path.exists():
                    raise FileNotFoundError(reference_path)
                reference_keys = load_reference_r_keys(reference_path)
                missing = sorted(reference_keys - set(blocks_by_r))
                if missing:
                    raise ValueError(f"{material_id}: missing reference R blocks in prediction: {missing[:10]}")
                blocks_by_r = {key: blocks_by_r[key] for key in sorted(reference_keys)}
            sample_dir = out_dir / material_id
            csr_path = sample_dir / args.csr_name
            nnz = write_abacus_csr(csr_path, batch, blocks_by_r, norb, args.threshold, args.matrix_label)
            rows.append(
                {
                    "material_id": material_id,
                    "csr_path": str(csr_path),
                    "norb": norb,
                    "n_r_blocks": len(blocks_by_r),
                    "nnz": nnz,
                    "mae": f"{sample_mae:.12g}",
                    "threshold": args.threshold,
                }
            )
            print(f"[export_hamgnn_h_csr] {args.source} {material_id} norb={norb} R={len(blocks_by_r)} nnz={nnz} mae={sample_mae:.12g}", flush=True)
            del graph, batch, pred
            if device.type == "cuda":
                torch.cuda.empty_cache()

    manifest = out_dir / "manifest.csv"
    with manifest.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["material_id", "csr_path", "norb", "n_r_blocks", "nnz", "mae", "threshold"])
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "config": args.config,
        "checkpoint": args.checkpoint,
        "source": args.source,
        "graph_dir": args.graph_dir,
        "basis_def": args.basis_def,
        "out_dir": str(out_dir),
        "samples": len(rows),
        "manifest": str(manifest),
        "device": str(device),
        "matrix_label": args.matrix_label,
        "complete_hermitian": not args.no_complete_hermitian,
        "reference_csr_root": args.reference_csr_root,
        "reference_sidecar_path": str(getattr(config.dataset_params, "reference_sidecar_path", "") or ""),
        "reference_sidecars_attached": len(reference_sidecars),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
