#!/usr/bin/env python3
"""Run a NextHAM core smoke test on spin=1 H-delta graph-cache data."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

from prepare_hamgnn_graph_cache import read_orbital_types, sample_basis_indices


DEFAULT_PSEUDO_DIR = "/path/to/abacus/sg15oncv"
DEFAULT_ORBITAL_DIR = "/path/to/abacus/OrbSG15std"


def add_nextham_to_path(repo_root: Path) -> None:
    nextham_root = repo_root / "third_party" / "NextHAM"
    sys.path.insert(0, str(nextham_root))


def element_orbital_basis(sample_dir: Path, z: torch.Tensor) -> tuple[torch.Tensor, list[list[int]]]:
    atom_orbital_types = read_orbital_types(sample_dir / "orbital_types.dat")
    if len(atom_orbital_types) != int(z.numel()):
        raise ValueError(f"{sample_dir}: orbital_types.dat does not match atom count")
    by_z: dict[int, list[int]] = {}
    for atomic_number, orbital_types in zip(z.tolist(), atom_orbital_types):
        old = by_z.get(int(atomic_number))
        if old is None:
            by_z[int(atomic_number)] = orbital_types
        elif old != orbital_types:
            raise ValueError(f"Inconsistent orbital_types for Z={int(atomic_number)} in {sample_dir}")
    index_to_z = torch.as_tensor(sorted(by_z), dtype=torch.long)
    orbital_types = [by_z[int(atomic_number)] for atomic_number in index_to_z.tolist()]
    return index_to_z, orbital_types


def make_nextham_kernel(index_to_z: torch.Tensor, orbital_types: list[list[int]], device: torch.device):
    from dataset_nano import DatasetInfo, config_set_target
    from tg_src.e3modules import e3TensorDecomp

    conf = SimpleNamespace(
        target="hamiltonian",
        target_blocks_type="all",
        no_parity=False,
        convert_net_out=False,
    )
    dataset_info = DatasetInfo(spinful=False, index_to_Z=index_to_z, orbital_types=orbital_types)
    target_blocks, irreps_post_edge, net_out_irreps, net_out_info = config_set_target(dataset_info, conf, verbose=None)
    kernel = e3TensorDecomp(
        net_out_irreps,
        net_out_info.js,
        torch.get_default_dtype(),
        spinful=False,
        no_parity=False,
        if_sort=False,
        device_torch=device,
    )
    return kernel, target_blocks, net_out_info, irreps_post_edge


def full_edge_geometry(graph: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    node_count = int(graph.z.numel())
    onsite_src = torch.arange(node_count, dtype=torch.long)
    onsite_dst = torch.arange(node_count, dtype=torch.long)
    onsite_vec = torch.zeros((node_count, 3), dtype=torch.float32)

    off_src = graph.edge_index[0].detach().cpu().long()
    off_dst = graph.edge_index[1].detach().cpu().long()
    pos = graph.pos.detach().cpu().float()
    if pos.ndim == 1 and pos.numel() == 3:
        pos = pos.view(1, 3)
    if pos.ndim != 2 or pos.shape[1] != 3:
        raise ValueError(f"Unexpected graph.pos shape: {tuple(pos.shape)}")
    nbr_shift = graph.nbr_shift.detach().cpu().float()
    if nbr_shift.ndim == 1 and nbr_shift.numel() == 3:
        nbr_shift = nbr_shift.view(1, 3)
    if nbr_shift.ndim == 2 and nbr_shift.shape[0] == 3 and nbr_shift.shape[1] == off_src.numel():
        nbr_shift = nbr_shift.t().contiguous()
    if nbr_shift.shape != (off_src.numel(), 3):
        raise ValueError(
            f"Unexpected graph.nbr_shift shape: {tuple(nbr_shift.shape)} for {off_src.numel()} offsite edges"
        )
    off_vec = (
        pos[off_dst]
        + nbr_shift
        - pos[off_src]
    )

    edge_src = torch.cat([onsite_src, off_src], dim=0)
    edge_dst = torch.cat([onsite_dst, off_dst], dim=0)
    edge_vec = torch.cat([onsite_vec, off_vec], dim=0)
    return edge_src, edge_dst, edge_vec


def packed_to_target(
    packed_values: torch.Tensor,
    graph: Any,
    sample_dir: Path,
    net_out_info: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
    z = graph.z.detach().cpu().long()
    edge_src, edge_dst, _edge_vec = full_edge_geometry(graph)
    atom_basis_slots = sample_basis_indices(sample_dir)
    basis_slots_by_z: dict[int, list[int]] = {}
    for atom_idx, atomic_number in enumerate(z.tolist()):
        basis_slots_by_z.setdefault(int(atomic_number), atom_basis_slots[atom_idx])
    out_slices = net_out_info.slices
    target = torch.zeros((packed_values.shape[0], out_slices[-1]), dtype=packed_values.dtype)
    mask = torch.zeros_like(target, dtype=torch.bool)

    packed_np = packed_values.detach().cpu().numpy().reshape(packed_values.shape[0], 40, 40)
    edge_src_np = edge_src.numpy()
    edge_dst_np = edge_dst.numpy()
    z_np = z.numpy()

    for out_idx, equivariant_block in enumerate(net_out_info.blocks):
        out_slice = slice(out_slices[out_idx], out_slices[out_idx + 1])
        for z_pair, block_slice in equivariant_block.items():
            z_i, z_j = [int(item) for item in z_pair.split()]
            matching_edges_np = np.nonzero((z_np[edge_src_np] == z_i) & (z_np[edge_dst_np] == z_j))[0]
            if matching_edges_np.size == 0:
                continue
            i_slice = slice(block_slice[0], block_slice[1])
            j_slice = slice(block_slice[2], block_slice[3])
            slot_i = basis_slots_by_z[z_i]
            slot_j = basis_slots_by_z[z_j]
            full_blocks = packed_np[matching_edges_np][:, slot_i, :][:, :, slot_j]
            blocks = full_blocks[:, i_slice, j_slice].reshape(matching_edges_np.size, -1)
            matching_edges = torch.as_tensor(matching_edges_np, dtype=torch.long)
            target[matching_edges, out_slice] = torch.as_tensor(blocks, dtype=target.dtype)
            mask[matching_edges, out_slice] = True
    return target, mask


def node_atom_indices(z: torch.Tensor, index_to_z: torch.Tensor) -> torch.Tensor:
    lookup = {int(atomic_number): idx for idx, atomic_number in enumerate(index_to_z.tolist())}
    return torch.as_tensor([lookup[int(atomic_number)] for atomic_number in z.tolist()], dtype=torch.long)


def run_smoke(args: argparse.Namespace) -> dict[str, Any]:
    repo_root = Path(args.repo_root).resolve()
    add_nextham_to_path(repo_root)
    from nets import model_entrypoint

    device = torch.device("cuda:0" if torch.cuda.is_available() and not args.cpu else "cpu")
    graph = torch.load(args.graph_pt, map_location="cpu", weights_only=False)
    if args.sidecar_pt:
        sidecar = torch.load(args.sidecar_pt, map_location="cpu", weights_only=False)
        graph.Hon0 = sidecar["Hon0"]
        graph.Hoff0 = sidecar["Hoff0"]
        hamiltonian0 = torch.cat([graph.Hon0, graph.Hoff0], dim=0)
        delta_hamiltonian = graph.hamiltonian - hamiltonian0
        sidecar_source = str(args.sidecar_pt)
    else:
        hamiltonian0 = graph.hamiltonian0
        delta_hamiltonian = graph.delta_hamiltonian
        sidecar_source = ""
    sample_dir = Path(args.matrix_root) / str(graph.material_id)
    index_to_z, orbital_types = element_orbital_basis(sample_dir, graph.z)
    kernel, _target_blocks, net_out_info, irreps_edge = make_nextham_kernel(index_to_z, orbital_types, device)

    h0_target, h0_mask = packed_to_target(hamiltonian0, graph, sample_dir, net_out_info)
    delta_target, delta_mask = packed_to_target(delta_hamiltonian, graph, sample_dir, net_out_info)
    overlap_target, overlap_mask = packed_to_target(graph.overlap, graph, sample_dir, net_out_info)
    combined_mask = h0_mask & delta_mask & overlap_mask
    if not bool(combined_mask.any()):
        raise ValueError("No valid target entries were mapped from packed graph blocks")

    h0_net = kernel.get_net_out(h0_target.to(device))
    model_factory = model_entrypoint(args.model_name)
    model = model_factory(
        irreps_in=None,
        irreps_edge=irreps_edge,
        radius=args.radius,
        num_basis=args.num_basis,
        task_mean=0.0,
        task_std=1.0,
        atomref=None,
        start_layer=0,
        drop_path_rate=0.0,
        with_trace=args.with_trace,
        trace_out_len=len(net_out_info.js),
        use_w2v=False,
    ).to(device)
    model.train()

    edge_src, edge_dst, edge_vec = full_edge_geometry(graph)
    edge_src = edge_src.to(device)
    edge_dst = edge_dst.to(device)
    edge_vec = edge_vec.to(device)
    batch = torch.zeros((graph.z.numel(),), dtype=torch.long, device=device)
    node_atom = node_atom_indices(graph.z.detach().cpu().long(), index_to_z).to(device)

    pred_net, pred_trace, mask_dis = model(
        weak_ham_in=h0_net,
        node_num=int(graph.z.numel()),
        edge_src=edge_src,
        edge_dst=edge_dst,
        edge_vec=edge_vec,
        batch=batch,
        node_atom=node_atom,
        use_sep=False,
        range_dis=[0.0, args.radius],
    )
    pred_delta = kernel.get_H(pred_net)
    label = delta_target.to(device)
    mask = combined_mask.to(device)
    loss = torch.mean(torch.abs((pred_delta - label)[mask]))
    if args.backward:
        loss.backward()

    return {
        "ok": True,
        "material_id": str(graph.material_id),
        "sidecar_source": sidecar_source,
        "device": str(device),
        "spinful": False,
        "abacus_reference": {
            "pseudo_dir": args.pseudo_dir,
            "orbital_dir": args.orbital_dir,
            "note": "Smoke uses actual spin=1 orbital_types.dat from processed NPZ data; these paths document the ABACUS basis source.",
        },
        "index_to_z": index_to_z.tolist(),
        "orbital_types": orbital_types,
        "irreps_edge_dim": int(irreps_edge.dim),
        "target_dim": int(net_out_info.slices[-1]),
        "h0_net_shape": list(h0_net.shape),
        "pred_net_shape": list(pred_net.shape),
        "pred_delta_shape": list(pred_delta.shape),
        "pred_trace_shape": list(pred_trace.shape) if hasattr(pred_trace, "shape") else None,
        "mask_dis_sum": float(mask_dis.sum().detach().cpu()),
        "valid_target_entries": int(mask.sum().detach().cpu()),
        "h0_abs_sum": float(h0_target.abs().sum()),
        "delta_meanabs": float(delta_target[combined_mask].abs().mean()),
        "overlap_meanabs": float(overlap_target[combined_mask].abs().mean()),
        "loss_mae": float(loss.detach().cpu()),
        "backward": bool(args.backward),
        "finite": bool(
            torch.isfinite(h0_net).all()
            and torch.isfinite(pred_net).all()
            and torch.isfinite(pred_delta).all()
            and torch.isfinite(loss)
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", default=Path.cwd())
    parser.add_argument("--graph-pt", type=Path, required=True)
    parser.add_argument("--sidecar-pt", type=Path)
    parser.add_argument("--matrix-root", type=Path, required=True)
    parser.add_argument("--model-name", default="graph_attention_transformer_nonlinear_materials_ham_soc")
    parser.add_argument("--radius", type=float, default=8.0)
    parser.add_argument("--num-basis", type=int, default=64)
    parser.add_argument("--with-trace", action="store_true")
    parser.add_argument("--backward", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--pseudo-dir", default=DEFAULT_PSEUDO_DIR)
    parser.add_argument("--orbital-dir", default=DEFAULT_ORBITAL_DIR)
    parser.add_argument("--out-json", type=Path)
    args = parser.parse_args()

    report = run_smoke(args)
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
