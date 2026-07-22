#!/usr/bin/env python3
"""Train NextHAM on fixed H graphs paired with one-step sidecar tensors."""

from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import csv
import json
import os
import random
import sys
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from nextham_spin1_smoke import (
    add_nextham_to_path,
    full_edge_geometry,
    node_atom_indices,
    packed_to_target,
)
from prepare_hamgnn_graph_cache import read_orbital_types


METRIC_COLUMNS = [
    "step",
    "epoch",
    "split",
    "material_id",
    "training/total_loss_step",
    "validation/total_loss",
    "lr",
    "edges",
    "valid_entries",
    "elapsed_s",
]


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


def init_distributed() -> tuple[int, int, int, bool]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world_size > 1
    if distributed:
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
    return rank, world_size, local_rank, distributed


def cleanup_distributed(distributed: bool) -> None:
    if distributed and dist.is_initialized():
        dist.destroy_process_group()


def is_main_process(rank: int) -> bool:
    return rank == 0


def mean_across_ranks(value: float, device: torch.device, distributed: bool) -> float:
    if not distributed:
        return value
    tensor = torch.tensor([value], dtype=torch.float32, device=device)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    tensor /= dist.get_world_size()
    return float(tensor.cpu())


def read_global_basis_from_metadata(ids: list[str], matrix_root: Path, cache_json: Path) -> tuple[torch.Tensor, list[list[int]]]:
    if cache_json.is_file():
        raw = json.loads(cache_json.read_text())
        return torch.as_tensor(raw["index_to_z"], dtype=torch.long), [[int(x) for x in row] for row in raw["orbital_types"]]

    by_z: dict[int, list[int]] = {}
    for idx, mid in enumerate(ids, start=1):
        sample_dir = matrix_root / mid
        z_values = [int(line.strip()) for line in (sample_dir / "element.dat").read_text().splitlines() if line.strip()]
        orbitals = read_orbital_types(sample_dir / "orbital_types.dat")
        if len(z_values) != len(orbitals):
            raise ValueError(f"{mid}: element.dat and orbital_types.dat length mismatch")
        for z, orbital_types in zip(z_values, orbitals):
            old = by_z.get(z)
            if old is None:
                by_z[z] = orbital_types
            elif old != orbital_types:
                raise ValueError(f"{mid}: inconsistent orbital_types for Z={z}: {old} vs {orbital_types}")
        if idx % 5000 == 0:
            print(json.dumps({"event": "basis_scan", "done": idx, "elements": len(by_z)}), flush=True)

    index_to_z = torch.as_tensor(sorted(by_z), dtype=torch.long)
    orbital_types = [by_z[int(z)] for z in index_to_z.tolist()]
    cache_json.parent.mkdir(parents=True, exist_ok=True)
    cache_json.write_text(json.dumps({"index_to_z": index_to_z.tolist(), "orbital_types": orbital_types}, indent=2) + "\n")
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
    _target_blocks, irreps_post_edge, net_out_irreps, net_out_info = config_set_target(dataset_info, conf, verbose=None)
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


@dataclass
class PreparedSample:
    material_id: str
    z_numel: int
    h0_target: torch.Tensor
    delta_target: torch.Tensor
    mask: torch.Tensor
    edge_src: torch.Tensor
    edge_dst: torch.Tensor
    edge_vec: torch.Tensor
    node_atom: torch.Tensor
    edges: int
    valid_entries: int
    load_s: float
    prepare_s: float


def prepare_sample_cpu(
    mid: str,
    graph_root: Path,
    sidecar_root: Path,
    matrix_root: Path,
    net_out_info: Any,
    index_to_z_cpu: torch.Tensor,
) -> PreparedSample:
    t0 = time.time()
    graph = load_sample(mid, graph_root, sidecar_root)
    load_s = time.time() - t0

    t1 = time.time()
    sample_dir = matrix_root / mid
    h0_target, h0_mask = packed_to_target(graph.hamiltonian0, graph, sample_dir, net_out_info)
    delta_target, delta_mask = packed_to_target(graph.delta_hamiltonian, graph, sample_dir, net_out_info)
    overlap_target, overlap_mask = packed_to_target(graph.overlap, graph, sample_dir, net_out_info)
    mask = h0_mask & delta_mask & overlap_mask
    if not bool(mask.any()):
        raise ValueError(f"{mid}: no valid target entries")

    edge_src, edge_dst, edge_vec = full_edge_geometry(graph)
    node_atom = node_atom_indices(graph.z.detach().cpu().long(), index_to_z_cpu)
    prepare_s = time.time() - t1
    return PreparedSample(
        material_id=mid,
        z_numel=int(graph.z.numel()),
        h0_target=h0_target,
        delta_target=delta_target,
        mask=mask,
        edge_src=edge_src,
        edge_dst=edge_dst,
        edge_vec=edge_vec,
        node_atom=node_atom,
        edges=int(delta_target.shape[0]),
        valid_entries=int(mask.sum()),
        load_s=load_s,
        prepare_s=prepare_s,
    )


def iter_prepared_samples(
    ids: list[str],
    graph_root: Path,
    sidecar_root: Path,
    matrix_root: Path,
    net_out_info: Any,
    index_to_z_cpu: torch.Tensor,
    workers: int,
    buffer_size: int,
) -> Iterator[PreparedSample]:
    if workers <= 0:
        for mid in ids:
            yield prepare_sample_cpu(mid, graph_root, sidecar_root, matrix_root, net_out_info, index_to_z_cpu)
        return

    def submit_one(executor: ThreadPoolExecutor, mid: str):
        return executor.submit(
            prepare_sample_cpu,
            mid,
            graph_root,
            sidecar_root,
            matrix_root,
            net_out_info,
            index_to_z_cpu,
        )

    pending = {}
    id_iter = iter(ids)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for _ in range(max(buffer_size, workers)):
            try:
                mid = next(id_iter)
            except StopIteration:
                break
            pending[submit_one(executor, mid)] = mid

        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for fut in done:
                pending.pop(fut)
                yield fut.result()
                try:
                    mid = next(id_iter)
                except StopIteration:
                    continue
                pending[submit_one(executor, mid)] = mid


def load_prepared_sample(mid: str, prepared_cache_root: Path) -> PreparedSample:
    t0 = time.time()
    obj = torch.load(prepared_cache_root / f"{mid}.pt", map_location="cpu", weights_only=False)
    load_s = time.time() - t0
    return PreparedSample(
        material_id=str(obj.get("material_id", mid)),
        z_numel=int(obj["z_numel"]),
        h0_target=obj["h0_target"],
        delta_target=obj["delta_target"],
        mask=obj["mask"],
        edge_src=obj["edge_src"],
        edge_dst=obj["edge_dst"],
        edge_vec=obj["edge_vec"],
        node_atom=obj["node_atom"],
        edges=int(obj.get("edges", obj["h0_target"].shape[0])),
        valid_entries=int(obj.get("valid_entries", obj["mask"].sum())),
        load_s=load_s,
        prepare_s=0.0,
    )


def iter_cached_samples(
    ids: list[str],
    prepared_cache_root: Path,
    workers: int,
    buffer_size: int,
) -> Iterator[PreparedSample]:
    if workers <= 0:
        for mid in ids:
            yield load_prepared_sample(mid, prepared_cache_root)
        return

    def submit_one(executor: ThreadPoolExecutor, mid: str):
        return executor.submit(load_prepared_sample, mid, prepared_cache_root)

    pending = {}
    id_iter = iter(ids)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for _ in range(max(buffer_size, workers)):
            try:
                mid = next(id_iter)
            except StopIteration:
                break
            pending[submit_one(executor, mid)] = mid

        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for fut in done:
                pending.pop(fut)
                yield fut.result()
                try:
                    mid = next(id_iter)
                except StopIteration:
                    continue
                pending[submit_one(executor, mid)] = mid


def make_sample_iter(
    ids: list[str],
    args: argparse.Namespace,
    net_out_info: Any,
    index_to_z_cpu: torch.Tensor,
) -> Iterator[PreparedSample]:
    if args.prepared_cache_root:
        return iter_cached_samples(ids, args.prepared_cache_root, args.prefetch_workers, args.prefetch_buffer)
    return iter_prepared_samples(
        ids,
        args.graph_root,
        args.sidecar_root,
        args.matrix_root,
        net_out_info,
        index_to_z_cpu,
        args.prefetch_workers,
        args.prefetch_buffer,
    )


def run_prepared(
    sample: PreparedSample,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None,
    kernel: Any,
    device: torch.device,
    radius: float,
) -> dict[str, Any]:
    t0 = time.time()
    h0_net = kernel.get_net_out(sample.h0_target.to(device))
    edge_src = sample.edge_src.to(device)
    edge_dst = sample.edge_dst.to(device)
    edge_vec = sample.edge_vec.to(device)
    batch = torch.zeros((sample.z_numel,), dtype=torch.long, device=device)
    node_atom = sample.node_atom.to(device)

    train = optimizer is not None
    model.train(train)
    with torch.set_grad_enabled(train):
        pred_net, _pred_trace, mask_dis = model(
            weak_ham_in=h0_net,
            node_num=sample.z_numel,
            edge_src=edge_src,
            edge_dst=edge_dst,
            edge_vec=edge_vec,
            batch=batch,
            node_atom=node_atom,
            use_sep=False,
            range_dis=[0.0, radius],
        )
        pred_delta = kernel.get_H(pred_net)
        label = sample.delta_target.to(device)
        mask_device = sample.mask.to(device)
        loss = torch.mean(torch.abs((pred_delta - label)[mask_device]))
        finite = bool(torch.isfinite(pred_delta).all() and torch.isfinite(loss))
        if not finite:
            raise FloatingPointError(f"{sample.material_id}: non-finite prediction or loss")
        if train:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

    return {
        "material_id": sample.material_id,
        "loss": float(loss.detach().cpu()),
        "edges": sample.edges,
        "valid_entries": sample.valid_entries,
        "mask_dis_sum": float(mask_dis.sum().detach().cpu()),
        "load_s": sample.load_s,
        "prepare_s": sample.prepare_s,
        "compute_s": time.time() - t0,
    }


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
    sample = prepare_sample_cpu(mid, graph_root, sidecar_root, matrix_root, net_out_info, index_to_z.detach().cpu())
    return run_prepared(sample, model, optimizer, kernel, device, radius)


class MetricsWriter:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("a", newline="")
        self._writer = csv.DictWriter(self._fh, fieldnames=METRIC_COLUMNS)
        if self.path.stat().st_size == 0:
            self._writer.writeheader()
            self._fh.flush()

    def write(self, row: dict[str, Any]) -> None:
        self._writer.writerow({key: row.get(key, "") for key in METRIC_COLUMNS})
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    global_step: int,
    best_val: float,
    args: argparse.Namespace,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "model": (model.module if isinstance(model, DistributedDataParallel) else model).state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "global_step": global_step,
            "best_val": best_val,
            "args": vars(args),
        },
        tmp,
    )
    tmp.replace(path)


def load_checkpoint(path: Path, model: torch.nn.Module, optimizer: torch.optim.Optimizer) -> tuple[int, int, float]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    (model.module if isinstance(model, DistributedDataParallel) else model).load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    return int(ckpt["epoch"]), int(ckpt["global_step"]), float(ckpt.get("best_val", float("inf")))


def evaluate(
    ids: list[str],
    model: torch.nn.Module,
    kernel: Any,
    net_out_info: Any,
    index_to_z: torch.Tensor,
    args: argparse.Namespace,
    device: torch.device,
    epoch: int,
    global_step: int,
    metrics: MetricsWriter,
) -> float:
    val_ids = ids if args.max_val_steps <= 0 else ids[: args.max_val_steps]
    losses: list[float] = []
    t0 = time.time()
    for idx, sample in enumerate(
        make_sample_iter(
            val_ids,
            args,
            net_out_info,
            index_to_z.detach().cpu(),
        ),
        start=1,
    ):
        row = run_prepared(
            sample,
            model,
            None,
            kernel,
            device,
            args.radius,
        )
        losses.append(row["loss"])
        if idx % args.print_freq == 0 or idx == len(val_ids):
            print(json.dumps({"event": "val_step", "epoch": epoch, "idx": idx, "total": len(val_ids), **row}), flush=True)
    val_loss = sum(losses) / max(len(losses), 1)
    metrics.write(
        {
            "step": global_step,
            "epoch": epoch,
            "split": "val",
            "validation/total_loss": val_loss,
            "elapsed_s": time.time() - t0,
        }
    )
    print(json.dumps({"event": "validation", "epoch": epoch, "step": global_step, "loss": val_loss}), flush=True)
    return val_loss


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--graph-root", type=Path, required=True)
    parser.add_argument("--sidecar-root", type=Path, required=True)
    parser.add_argument("--matrix-root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--global-basis-json", type=Path, required=True)
    parser.add_argument("--model-name", default="graph_attention_transformer_nonlinear_materials_ham_soc")
    parser.add_argument("--radius", type=float, default=8.0)
    parser.add_argument("--num-basis", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-train-steps", type=int, default=0, help="0 means full train split per epoch.")
    parser.add_argument("--max-val-steps", type=int, default=0, help="0 means full val split.")
    parser.add_argument("--val-interval-steps", type=int, default=0, help="0 means validate only at epoch end.")
    parser.add_argument("--checkpoint-interval-steps", type=int, default=200)
    parser.add_argument("--print-freq", type=int, default=20)
    parser.add_argument("--prefetch-workers", type=int, default=0, help="CPU worker threads for loading and target packing; 0 disables prefetch.")
    parser.add_argument("--prefetch-buffer", type=int, default=4, help="Number of prepared samples queued ahead of the GPU loop.")
    parser.add_argument("--prepared-cache-root", type=Path, help="Use full prepared cache .pt files instead of building targets during training.")
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()

    rank, world_size, local_rank, distributed = init_distributed()
    set_seed(args.seed)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    if is_main_process(rank):
        (args.run_dir / "config.json").write_text(json.dumps(vars(args), indent=2, sort_keys=True, default=str) + "\n")

    add_nextham_to_path(args.repo_root.resolve())
    from nets import model_entrypoint

    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    train_ids = read_ids(args.split_dir / "train_ids.txt", args.max_train_steps if args.max_train_steps > 0 else None)
    val_ids = read_ids(args.split_dir / "val_ids.txt", args.max_val_steps if args.max_val_steps > 0 else None)
    all_ids = read_ids(args.split_dir / "all_ids.txt")
    index_to_z, orbital_types = read_global_basis_from_metadata(all_ids, args.matrix_root, args.global_basis_json)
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
    if distributed:
        model = DistributedDataParallel(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=True,
        )
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    start_epoch = 0
    global_step = 0
    best_val = float("inf")
    if args.resume and args.resume.is_file():
        start_epoch, global_step, best_val = load_checkpoint(args.resume, model, optimizer)
        if is_main_process(rank):
            print(json.dumps({"event": "resume", "epoch": start_epoch, "global_step": global_step, "best_val": best_val}), flush=True)

    metrics = MetricsWriter(args.run_dir / "csv_logs" / "metrics.csv") if is_main_process(rank) else None
    checkpoints = args.run_dir / "checkpoints"
    report = {
        "device": str(device),
        "train_samples": len(train_ids),
        "val_samples": len(val_ids),
        "index_to_z": index_to_z.tolist(),
        "target_dim": int(net_out_info.slices[-1]),
        "irreps_edge_dim": int(irreps_edge.dim),
        "world_size": world_size,
        "rank": rank,
        "prepared_cache_root": str(args.prepared_cache_root) if args.prepared_cache_root else "",
    }
    if is_main_process(rank):
        (args.run_dir / "run_info.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        print(json.dumps({"event": "start", **report}), flush=True)

    try:
        for epoch in range(start_epoch, args.epochs):
            shuffled = list(train_ids)
            random.Random(args.seed + epoch).shuffle(shuffled)
            if distributed:
                usable = (len(shuffled) // world_size) * world_size
                shuffled = shuffled[:usable]
                shuffled = shuffled[rank::world_size]
            epoch_losses: list[float] = []
            t_epoch = time.time()
            prepared_iter = make_sample_iter(
                shuffled,
                args,
                net_out_info,
                index_to_z.detach().cpu(),
            )
            for local_step, sample in enumerate(prepared_iter, start=1):
                t0 = time.time()
                row = run_prepared(
                    sample,
                    model,
                    optimizer,
                    kernel,
                    device,
                    args.radius,
                )
                global_step += 1
                epoch_losses.append(row["loss"])
                mean_loss = mean_across_ranks(row["loss"], device, distributed)
                if is_main_process(rank) and metrics is not None:
                    metrics.write(
                        {
                            "step": global_step,
                            "epoch": epoch,
                            "split": "train",
                            "material_id": row["material_id"],
                            "training/total_loss_step": mean_loss,
                            "lr": optimizer.param_groups[0]["lr"],
                            "edges": row["edges"],
                            "valid_entries": row["valid_entries"],
                            "elapsed_s": time.time() - t0,
                        }
                    )
                if is_main_process(rank) and (local_step % args.print_freq == 0 or local_step == len(shuffled)):
                    print(
                        json.dumps(
                            {
                                "event": "train_step",
                                "epoch": epoch,
                                "local_step": local_step,
                                "global_step": global_step,
                                "world_size": world_size,
                                "mean_loss": mean_loss,
                                **row,
                            }
                        ),
                        flush=True,
                    )
                if is_main_process(rank) and args.checkpoint_interval_steps > 0 and global_step % args.checkpoint_interval_steps == 0:
                    save_checkpoint(checkpoints / "latest.pt", model, optimizer, epoch, global_step, best_val, args)
                    save_checkpoint(checkpoints / f"step_{global_step:08d}.pt", model, optimizer, epoch, global_step, best_val, args)
                do_validate = args.val_interval_steps > 0 and global_step % args.val_interval_steps == 0
                if is_main_process(rank) and do_validate:
                    assert metrics is not None
                    eval_model = model.module if isinstance(model, DistributedDataParallel) else model
                    val_loss = evaluate(val_ids, eval_model, kernel, net_out_info, index_to_z, args, device, epoch, global_step, metrics)
                    if val_loss < best_val:
                        best_val = val_loss
                        save_checkpoint(checkpoints / "best.pt", model, optimizer, epoch, global_step, best_val, args)
                if distributed and do_validate:
                    obj = [best_val]
                    dist.broadcast_object_list(obj, src=0)
                    best_val = float(obj[0])
            train_epoch_loss = sum(epoch_losses) / max(len(epoch_losses), 1)
            train_epoch_loss = mean_across_ranks(train_epoch_loss, device, distributed)
            if is_main_process(rank) and metrics is not None:
                metrics.write(
                    {
                        "step": global_step,
                        "epoch": epoch,
                        "split": "train_epoch",
                        "training/total_loss_step": train_epoch_loss,
                        "elapsed_s": time.time() - t_epoch,
                    }
                )
                eval_model = model.module if isinstance(model, DistributedDataParallel) else model
                val_loss = evaluate(val_ids, eval_model, kernel, net_out_info, index_to_z, args, device, epoch, global_step, metrics)
                if val_loss < best_val:
                    best_val = val_loss
                    save_checkpoint(checkpoints / "best.pt", model, optimizer, epoch + 1, global_step, best_val, args)
                save_checkpoint(checkpoints / "latest.pt", model, optimizer, epoch + 1, global_step, best_val, args)
                save_checkpoint(checkpoints / f"epoch_{epoch + 1:04d}.pt", model, optimizer, epoch + 1, global_step, best_val, args)
            if distributed:
                dist.barrier()
    finally:
        if metrics is not None:
            metrics.close()
        cleanup_distributed(distributed)


if __name__ == "__main__":
    main()
