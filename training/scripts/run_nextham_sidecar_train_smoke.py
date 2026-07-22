#!/usr/bin/env python3
"""Run a small NextHAM training smoke on fixed H graphs plus one-step sidecars."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

from nextham_spin1_smoke import (
    add_nextham_to_path,
    full_edge_geometry,
    node_atom_indices,
    packed_to_target,
)
from prepare_hamgnn_graph_cache import read_orbital_types


def material_id(value: str) -> str:
    name = Path(value.strip()).name
    return name[:-3] if name.endswith(".pt") else Path(name).stem


def read_ids(path: Path, limit: int | None = None) -> list[str]:
    ids = [material_id(line) for line in path.read_text().splitlines() if line.strip()]
    return ids[:limit] if limit else ids


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def graph_element_orbitals(graph: Any, sample_dir: Path) -> dict[int, list[int]]:
    atom_orbital_types = read_orbital_types(sample_dir / "orbital_types.dat")
    if len(atom_orbital_types) != int(graph.z.numel()):
        raise ValueError(f"{sample_dir}: orbital_types.dat does not match atom count")
    by_z: dict[int, list[int]] = {}
    for atomic_number, orbital_types in zip(graph.z.tolist(), atom_orbital_types):
        old = by_z.get(int(atomic_number))
        if old is None:
            by_z[int(atomic_number)] = orbital_types
        elif old != orbital_types:
            raise ValueError(f"Inconsistent orbital_types for Z={int(atomic_number)} in {sample_dir}")
    return by_z


def build_global_basis(
    ids: list[str],
    graph_root: Path,
    matrix_root: Path,
    cache_json: Path | None,
    max_scan: int | None,
) -> tuple[torch.Tensor, list[list[int]]]:
    if cache_json and cache_json.is_file():
        raw = json.loads(cache_json.read_text())
        index_to_z = torch.as_tensor(raw["index_to_z"], dtype=torch.long)
        orbital_types = [[int(x) for x in row] for row in raw["orbital_types"]]
        return index_to_z, orbital_types

    by_z: dict[int, list[int]] = {}
    scan_ids = ids[:max_scan] if max_scan else ids
    for idx, mid in enumerate(scan_ids, start=1):
        graph = torch.load(graph_root / f"{mid}.pt", map_location="cpu", weights_only=False)
        sample_dir = matrix_root / mid
        for z, orbital_types in graph_element_orbitals(graph, sample_dir).items():
            old = by_z.get(z)
            if old is None:
                by_z[z] = orbital_types
            elif old != orbital_types:
                raise ValueError(f"Inconsistent global orbital_types for Z={z}: {old} vs {orbital_types}")
        if idx % 1000 == 0:
            print(json.dumps({"event": "basis_scan", "done": idx, "elements": len(by_z)}), flush=True)

    index_to_z = torch.as_tensor(sorted(by_z), dtype=torch.long)
    orbital_types = [by_z[int(z)] for z in index_to_z.tolist()]
    if cache_json:
        cache_json.parent.mkdir(parents=True, exist_ok=True)
        cache_json.write_text(
            json.dumps({"index_to_z": index_to_z.tolist(), "orbital_types": orbital_types}, indent=2) + "\n"
        )
    return index_to_z, orbital_types


def make_kernel(index_to_z: torch.Tensor, orbital_types: list[list[int]], device: torch.device):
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
    return kernel, net_out_info, irreps_post_edge


def load_sample(mid: str, graph_root: Path, sidecar_root: Path) -> Any:
    graph = torch.load(graph_root / f"{mid}.pt", map_location="cpu", weights_only=False)
    sidecar = torch.load(sidecar_root / f"{mid}.pt", map_location="cpu", weights_only=False)
    h0 = torch.cat([sidecar["Hon0"], sidecar["Hoff0"]], dim=0)
    if tuple(h0.shape) != tuple(graph.hamiltonian.shape):
        raise ValueError(f"{mid}: h0 shape {tuple(h0.shape)} != hamiltonian shape {tuple(graph.hamiltonian.shape)}")
    graph.hamiltonian0 = h0
    graph.delta_hamiltonian = graph.hamiltonian - h0
    return graph


def run_one(
    mid: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None,
    kernel: Any,
    net_out_info: Any,
    index_to_z: torch.Tensor,
    graph_root: Path,
    sidecar_root: Path,
    matrix_root: Path,
    device: torch.device,
    radius: float,
) -> dict[str, Any]:
    graph = load_sample(mid, graph_root, sidecar_root)
    sample_dir = matrix_root / mid
    h0_target, h0_mask = packed_to_target(graph.hamiltonian0, graph, sample_dir, net_out_info)
    delta_target, delta_mask = packed_to_target(graph.delta_hamiltonian, graph, sample_dir, net_out_info)
    overlap_target, overlap_mask = packed_to_target(graph.overlap, graph, sample_dir, net_out_info)
    mask = h0_mask & delta_mask & overlap_mask
    if not bool(mask.any()):
        raise ValueError(f"{mid}: no valid target entries")

    h0_net = kernel.get_net_out(h0_target.to(device))
    edge_src, edge_dst, edge_vec = full_edge_geometry(graph)
    edge_src = edge_src.to(device)
    edge_dst = edge_dst.to(device)
    edge_vec = edge_vec.to(device)
    batch = torch.zeros((graph.z.numel(),), dtype=torch.long, device=device)
    node_atom = node_atom_indices(graph.z.detach().cpu().long(), index_to_z).to(device)

    train = optimizer is not None
    model.train(train)
    with torch.set_grad_enabled(train):
        pred_net, _pred_trace, mask_dis = model(
            weak_ham_in=h0_net,
            node_num=int(graph.z.numel()),
            edge_src=edge_src,
            edge_dst=edge_dst,
            edge_vec=edge_vec,
            batch=batch,
            node_atom=node_atom,
            use_sep=False,
            range_dis=[0.0, radius],
        )
        pred_delta = kernel.get_H(pred_net)
        label = delta_target.to(device)
        mask_device = mask.to(device)
        loss = torch.mean(torch.abs((pred_delta - label)[mask_device]))
        if train:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

    return {
        "material_id": mid,
        "loss": float(loss.detach().cpu()),
        "target_dim": int(net_out_info.slices[-1]),
        "edges": int(pred_delta.shape[0]),
        "valid_entries": int(mask.sum()),
        "mask_dis_sum": float(mask_dis.sum().detach().cpu()),
        "finite": bool(torch.isfinite(pred_delta).all() and torch.isfinite(loss)),
    }


def run_steps(
    split: str,
    ids: list[str],
    steps: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None,
    kernel: Any,
    net_out_info: Any,
    index_to_z: torch.Tensor,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    rows = []
    t0 = time.time()
    for step, mid in enumerate(ids[:steps], start=1):
        row = run_one(
            mid,
            model,
            optimizer,
            kernel,
            net_out_info,
            index_to_z,
            args.graph_root,
            args.sidecar_root,
            args.matrix_root,
            device,
            args.radius,
        )
        row.update(split=split, step=step)
        rows.append(row)
        print(json.dumps({"event": "step", **row}), flush=True)
    losses = [row["loss"] for row in rows]
    return {
        "split": split,
        "steps": len(rows),
        "loss_mean": sum(losses) / max(len(losses), 1),
        "loss_last": losses[-1] if losses else None,
        "elapsed_s": time.time() - t0,
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--graph-root", type=Path, required=True)
    parser.add_argument("--sidecar-root", type=Path, required=True)
    parser.add_argument("--matrix-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--global-basis-json", type=Path)
    parser.add_argument("--basis-scan-limit", type=int)
    parser.add_argument("--train-steps", type=int, default=4)
    parser.add_argument("--val-steps", type=int, default=2)
    parser.add_argument("--model-name", default="graph_attention_transformer_nonlinear_materials_ham_soc")
    parser.add_argument("--radius", type=float, default=8.0)
    parser.add_argument("--num-basis", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    set_seed(args.seed)
    repo_root = args.repo_root.resolve()
    add_nextham_to_path(repo_root)
    from nets import model_entrypoint

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    train_ids = read_ids(args.split_dir / "train_ids.txt")
    val_ids = read_ids(args.split_dir / "val_ids.txt")
    basis_ids = train_ids[: args.train_steps] + val_ids[: args.val_steps]
    if args.basis_scan_limit:
        basis_ids = (train_ids + val_ids)[: args.basis_scan_limit]
    index_to_z, orbital_types = build_global_basis(
        basis_ids,
        args.graph_root,
        args.matrix_root,
        args.global_basis_json,
        None,
    )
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
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_report = run_steps("train", train_ids, args.train_steps, model, optimizer, kernel, net_out_info, index_to_z, args, device)
    val_report = run_steps("val", val_ids, args.val_steps, model, None, kernel, net_out_info, index_to_z, args, device)
    report = {
        "ok": True,
        "device": str(device),
        "index_to_z": index_to_z.tolist(),
        "orbital_types": orbital_types,
        "target_dim": int(net_out_info.slices[-1]),
        "irreps_edge_dim": int(irreps_edge.dim),
        "train": {key: value for key, value in train_report.items() if key != "rows"},
        "val": {key: value for key, value in val_report.items() if key != "rows"},
    }
    (args.out_dir / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    (args.out_dir / "steps.jsonl").write_text(
        "\n".join(json.dumps(row, sort_keys=True) for row in train_report["rows"] + val_report["rows"]) + "\n"
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
