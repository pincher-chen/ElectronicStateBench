#!/usr/bin/env python3
"""Restore NextHAM ``H0 + delta-H`` predictions and export ABACUS H(R) CSR.

The sidecar checkpoint predicts an equivariant residual in NextHAM's target
layout.  This script maps that residual back to the packed 40x40 NAO blocks,
adds it to the one-step Hamiltonian H0, projects inverse edge pairs onto the
Hermitian subspace, and writes ``hrs1_nao.csr`` for ``init_chg=hr``.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from export_hamgnn_h_csr import build_blocks, write_abacus_csr
from nextham_spin1_smoke import (
    add_nextham_to_path,
    full_edge_geometry,
    node_atom_indices,
    packed_to_target,
)
from prepare_hamgnn_graph_cache import sample_basis_indices
from train_nextham_sidecar import make_kernel


NAO_MAX = 40


def read_ids(path: Path | None, ids: str) -> list[str]:
    values: list[str] = []
    if path:
        values.extend(line.strip() for line in path.read_text().splitlines() if line.strip())
    if ids:
        values.extend(item.strip() for item in ids.split(",") if item.strip())
    return list(dict.fromkeys(Path(value).stem for value in values))


def target_to_packed(
    target: torch.Tensor,
    packed_template: torch.Tensor,
    graph: Any,
    sample_dir: Path,
    net_out_info: Any,
) -> torch.Tensor:
    """Inverse of ``packed_to_target`` for the physical orbital slots."""
    z = graph.z.detach().cpu().long()
    edge_src, edge_dst, _ = full_edge_geometry(graph)
    atom_slots = sample_basis_indices(sample_dir)
    slots_by_z: dict[int, list[int]] = {}
    for atom_idx, atomic_number in enumerate(z.tolist()):
        slots_by_z.setdefault(int(atomic_number), atom_slots[atom_idx])

    packed = packed_template.detach().cpu().clone().reshape(-1, NAO_MAX, NAO_MAX)
    target_cpu = target.detach().cpu()
    edge_src_np = edge_src.numpy()
    edge_dst_np = edge_dst.numpy()
    z_np = z.numpy()

    for out_idx, equivariant_block in enumerate(net_out_info.blocks):
        out_slice = slice(net_out_info.slices[out_idx], net_out_info.slices[out_idx + 1])
        for z_pair, block_slice in equivariant_block.items():
            z_i, z_j = (int(item) for item in z_pair.split())
            matching_np = np.nonzero((z_np[edge_src_np] == z_i) & (z_np[edge_dst_np] == z_j))[0]
            if matching_np.size == 0:
                continue
            i_slice = slice(block_slice[0], block_slice[1])
            j_slice = slice(block_slice[2], block_slice[3])
            slots_i = slots_by_z[z_i]
            slots_j = slots_by_z[z_j]
            block_shape = (i_slice.stop - i_slice.start, j_slice.stop - j_slice.start)
            values = target_cpu[torch.as_tensor(matching_np), out_slice].reshape(
                matching_np.size, *block_shape
            )
            for local_idx, edge_idx in enumerate(matching_np.tolist()):
                physical = packed[edge_idx][slots_i][:, slots_j].clone()
                physical[i_slice, j_slice] = values[local_idx]
                packed[edge_idx][np.ix_(slots_i, slots_j)] = physical
    return packed.reshape(packed_template.shape)


def project_hermitian(packed: torch.Tensor, graph: Any) -> tuple[torch.Tensor, float, float]:
    blocks = packed.detach().cpu().reshape(-1, NAO_MAX, NAO_MAX).clone()
    natoms = int(graph.z.numel())
    before_terms: list[torch.Tensor] = []
    for idx in range(natoms):
        before_terms.append((blocks[idx] - blocks[idx].T).abs())
        blocks[idx] = 0.5 * (blocks[idx] + blocks[idx].T)

    inv = graph.inv_edge_idx.detach().cpu().long()
    original = blocks.clone()
    for edge_idx, inverse_idx in enumerate(inv.tolist()):
        a_idx = natoms + edge_idx
        b_idx = natoms + inverse_idx
        before_terms.append((original[a_idx] - original[b_idx].T).abs())
        blocks[a_idx] = 0.5 * (original[a_idx] + original[b_idx].T)

    before = float(torch.cat([term.reshape(-1) for term in before_terms]).max()) if before_terms else 0.0
    after_terms: list[torch.Tensor] = []
    for idx in range(natoms):
        after_terms.append((blocks[idx] - blocks[idx].T).abs())
    for edge_idx, inverse_idx in enumerate(inv.tolist()):
        after_terms.append((blocks[natoms + edge_idx] - blocks[natoms + inverse_idx].T).abs())
    after = float(torch.cat([term.reshape(-1) for term in after_terms]).max()) if after_terms else 0.0
    return blocks.reshape(packed.shape), before, after


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--global-basis-json", type=Path, required=True)
    parser.add_argument("--graph-root", type=Path, required=True)
    parser.add_argument("--sidecar-root", type=Path, required=True)
    parser.add_argument("--matrix-root", type=Path, required=True)
    parser.add_argument("--ids-file", type=Path)
    parser.add_argument("--ids", default="")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model-name", default="graph_attention_transformer_nonlinear_materials_ham_soc")
    parser.add_argument("--radius", type=float, default=8.0)
    parser.add_argument("--num-basis", type=int, default=64)
    parser.add_argument("--threshold", type=float, default=1e-10)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--metrics-only", action="store_true", help="Evaluate H0 + delta-H without writing CSR files.")
    args = parser.parse_args()

    ids = read_ids(args.ids_file, args.ids)
    if not ids:
        raise SystemExit("No material ids provided")

    add_nextham_to_path(args.repo_root.resolve())
    from nets import model_entrypoint

    device = torch.device("cuda:0" if torch.cuda.is_available() and not args.cpu else "cpu")
    basis_payload = json.loads(args.global_basis_json.read_text())
    index_to_z = torch.as_tensor(basis_payload["index_to_z"], dtype=torch.long)
    orbital_types = [[int(value) for value in row] for row in basis_payload["orbital_types"]]
    kernel, net_out_info, irreps_edge = make_kernel(index_to_z, orbital_types, device)

    model = model_entrypoint(args.model_name)(
        irreps_in=None,
        irreps_edge=irreps_edge,
        radius=args.radius,
        num_basis=args.num_basis,
        task_mean=0.0,
        task_std=1.0,
        atomref=None,
        start_layer=0,
        drop_path_rate=0.0,
        with_trace=False,
        trace_out_len=len(net_out_info.js),
        use_w2v=False,
    ).to(device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    with torch.inference_mode():
        for mid in ids:
            graph = torch.load(args.graph_root / f"{mid}.pt", map_location="cpu", weights_only=False)
            sidecar = torch.load(args.sidecar_root / f"{mid}.pt", map_location="cpu", weights_only=False)
            h0_packed = torch.cat([sidecar["Hon0"], sidecar["Hoff0"]], dim=0)
            sample_dir = args.matrix_root / mid
            h0_target, h0_mask = packed_to_target(h0_packed, graph, sample_dir, net_out_info)
            true_target, true_mask = packed_to_target(graph.hamiltonian, graph, sample_dir, net_out_info)
            overlap_target, overlap_mask = packed_to_target(graph.overlap, graph, sample_dir, net_out_info)
            mask = h0_mask & true_mask & overlap_mask

            edge_src, edge_dst, edge_vec = full_edge_geometry(graph)
            pred_net, _trace, _mask_dis = model(
                weak_ham_in=kernel.get_net_out(h0_target.to(device)),
                node_num=int(graph.z.numel()),
                edge_src=edge_src.to(device),
                edge_dst=edge_dst.to(device),
                edge_vec=edge_vec.to(device),
                batch=torch.zeros(int(graph.z.numel()), dtype=torch.long, device=device),
                node_atom=node_atom_indices(graph.z.long(), index_to_z).to(device),
                use_sep=False,
                range_dis=[0.0, args.radius],
            )
            pred_delta = kernel.get_H(pred_net).cpu()
            full_target = h0_target + pred_delta
            restored = target_to_packed(full_target, h0_packed, graph, sample_dir, net_out_info)
            restored, hermitian_before, hermitian_after = project_hermitian(restored, graph)

            if args.metrics_only:
                csr_path, norb, blocks_by_r, nnz = "", 0, {}, 0
            else:
                basis_def: dict[int, list[int]] = {}
                for atom_idx, atomic_number in enumerate(graph.z.tolist()):
                    basis_def.setdefault(int(atomic_number), sample_basis_indices(sample_dir)[atom_idx])
                blocks_by_r, norb = build_blocks(graph, restored, basis_def, complete_hermitian=True)
                csr_path = args.out_dir / mid / "hrs1_nao.csr"
                nnz = write_abacus_csr(csr_path, graph, blocks_by_r, norb, args.threshold, "H")

            delta_true = true_target - h0_target
            delta_mae = float((pred_delta[mask] - delta_true[mask]).abs().mean())
            full_mae = float((full_target[mask] - true_target[mask]).abs().mean())
            row = {
                "material_id": mid,
                "csr_path": str(csr_path),
                "norb": norb,
                "n_r_blocks": len(blocks_by_r),
                "nnz": nnz,
                "delta_mae": f"{delta_mae:.12g}",
                "full_h_mae": f"{full_mae:.12g}",
                "hermitian_max_before": f"{hermitian_before:.12g}",
                "hermitian_max_after": f"{hermitian_after:.12g}",
            }
            rows.append(row)
            print(json.dumps(row, sort_keys=True), flush=True)

    fieldnames = list(rows[0])
    with (args.out_dir / "manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "checkpoint_global_step": int(checkpoint["global_step"]),
        "checkpoint_best_val": float(checkpoint.get("best_val", float("nan"))),
        "device": str(device),
        "samples": len(rows),
        "restoration": "H0 + predicted delta-H; physical NAO unpack; Hermitian pair projection",
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
