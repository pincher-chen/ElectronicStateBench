#!/usr/bin/env python3
"""Add one-step matrix inputs to existing graph-cache `.pt` files.

The one-step HCD data may be staged either as shard tarballs or as raw sample
directories containing ``OUT.Scf-Spinoff-H-One/output_HR0.npz``. This script
packs those blocks into the same 40x40 edge-block layout used by
``prepare_hamgnn_graph_cache.py`` and writes ``Hon0``, ``Hoff0``,
``Hon0`` and ``Hoff0`` into a copied graph object. Full mode also writes
``hamiltonian0`` and ``delta_hamiltonian`` for standalone smoke checks.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import tarfile
from pathlib import Path
from typing import Any

import numpy as np
import torch

from prepare_hamgnn_graph_cache import material_id, pack_block, sample_basis_indices
from prepare_matrix_dataset import parse_matrix_key, symmetrize_matrix_source


ONE_STEP_SUBDIR = "OUT.Scf-Spinoff-H-One"


def load_sample_ids(path: Path | None, sample_id: str | None, limit: int | None) -> list[str]:
    if sample_id:
        return [sample_id]
    if path is None:
        raise ValueError("Either --sample-id or --sample-list is required")
    ids = [material_id(line.strip()) for line in path.read_text().splitlines() if line.strip()]
    if limit is not None:
        ids = ids[:limit]
    return ids


def one_step_blocks_from_npz(payload: bytes, symmetrize: bool) -> dict[tuple[int, int, int, int, int], np.ndarray]:
    with np.load(io.BytesIO(payload), allow_pickle=False) as z:
        source = {key: z[key] for key in z.files}
    if symmetrize:
        source = symmetrize_matrix_source(source)
    blocks: dict[tuple[int, int, int, int, int], np.ndarray] = {}
    for key, value in source.items():
        parsed = parse_matrix_key(key)
        if parsed is not None:
            blocks[parsed] = value
    return blocks


def read_one_step_payload_from_shards(shard_paths: list[Path], mid: str, matrix_file: str) -> tuple[bytes, str]:
    preferred = f"{mid}/{ONE_STEP_SUBDIR}/{matrix_file}"
    fallback_suffix = f"/{preferred.split('/', 1)[1]}"
    for shard_path in shard_paths:
        with tarfile.open(shard_path, "r:gz") as tf:
            names = set(tf.getnames())
            member = preferred if preferred in names else None
            if member is None:
                matches = [name for name in names if name.endswith(fallback_suffix) and name.split("/", 1)[0] == mid]
                member = matches[0] if matches else None
            if member is None:
                continue
            fh = tf.extractfile(member)
            if fh is None:
                raise FileNotFoundError(member)
            return fh.read(), f"{shard_path}:{member}"
    raise FileNotFoundError(f"No one-step {matrix_file} found for {mid}")


def read_one_step_payload_from_index(shard_index: dict[str, dict[str, str]], mid: str) -> tuple[bytes, str]:
    rec = shard_index.get(mid)
    if rec is None:
        raise FileNotFoundError(f"No one-step shard-index record for {mid}")
    shard_path = Path(rec["shard"])
    member = rec["member"]
    with tarfile.open(shard_path, "r:gz") as tf:
        fh = tf.extractfile(member)
        if fh is None:
            raise FileNotFoundError(f"{shard_path}:{member}")
        return fh.read(), f"{shard_path}:{member}"


def read_one_step_payload_from_raw(one_step_root: Path, mid: str, matrix_file: str) -> tuple[bytes, str]:
    candidates = [
        one_step_root / mid / ONE_STEP_SUBDIR / matrix_file,
        one_step_root / mid / matrix_file,
    ]
    for path in candidates:
        if path.is_file():
            return path.read_bytes(), str(path)
    raise FileNotFoundError(f"No one-step {matrix_file} found for {mid} under {one_step_root}")


def pack_one_step_for_graph(
    graph: Any,
    sample_dir: Path,
    one_step_blocks: dict[tuple[int, int, int, int, int], np.ndarray],
) -> tuple[torch.Tensor, torch.Tensor, int]:
    atom_basis = sample_basis_indices(sample_dir)
    onsite: list[np.ndarray] = []
    missing = 0
    for atom_idx in range(1, len(atom_basis) + 1):
        key = (0, 0, 0, atom_idx, atom_idx)
        block = one_step_blocks.get(key)
        if block is None:
            missing += 1
            onsite.append(np.zeros((40 * 40,), dtype=np.float32))
        else:
            idx = atom_basis[atom_idx - 1]
            onsite.append(pack_block(block, idx, idx, f"one-step onsite {key}"))

    edge_index = graph.edge_index.detach().cpu().numpy()
    cell_shift = graph.cell_shift.detach().cpu().numpy()
    offsite: list[np.ndarray] = []
    for edge_idx in range(edge_index.shape[1]):
        i = int(edge_index[0, edge_idx]) + 1
        j = int(edge_index[1, edge_idx]) + 1
        rx, ry, rz = [int(x) for x in cell_shift[edge_idx].tolist()]
        key = (rx, ry, rz, i, j)
        block = one_step_blocks.get(key)
        if block is None:
            missing += 1
            offsite.append(np.zeros((40 * 40,), dtype=np.float32))
        else:
            offsite.append(pack_block(block, atom_basis[i - 1], atom_basis[j - 1], f"one-step edge {key}"))

    return (
        torch.as_tensor(np.stack(onsite), dtype=torch.float32),
        torch.as_tensor(np.stack(offsite), dtype=torch.float32),
        missing,
    )


def convert_one(
    mid: str,
    graph_root: Path,
    matrix_root: Path,
    one_step_root: Path,
    shard_paths: list[Path],
    shard_index: dict[str, dict[str, str]] | None,
    matrix_file: str,
    out_dir: Path,
    symmetrize: bool,
    overwrite: bool,
    skip_existing: bool,
    storage_mode: str,
    payload_source: tuple[bytes, str] | None = None,
) -> dict[str, Any]:
    out_path = out_dir / f"{mid}.pt"
    row: dict[str, Any] = {"material_id": mid, "ok": False, "pt": str(out_path), "error": ""}
    try:
        if out_path.exists() and skip_existing:
            row.update(ok=True, skipped=True, storage_mode=storage_mode)
            return row
        if out_path.exists() and not overwrite:
            raise FileExistsError(f"{out_path} exists; pass --overwrite")
        graph_path = graph_root / f"{mid}.pt"
        sample_dir = matrix_root / mid
        if not graph_path.is_file():
            raise FileNotFoundError(f"Missing graph file {graph_path}")
        if not sample_dir.is_dir():
            raise FileNotFoundError(f"Missing matrix sample dir {sample_dir}")

        if payload_source is not None:
            payload, source = payload_source
        elif shard_index is not None:
            payload, source = read_one_step_payload_from_index(shard_index, mid)
        elif shard_paths:
            payload, source = read_one_step_payload_from_shards(shard_paths, mid, matrix_file)
        else:
            payload, source = read_one_step_payload_from_raw(one_step_root, mid, matrix_file)
        blocks = one_step_blocks_from_npz(payload, symmetrize=symmetrize)
        graph = torch.load(graph_path, map_location="cpu", weights_only=False)
        hon0, hoff0, missing_blocks = pack_one_step_for_graph(graph, sample_dir, blocks)
        out_dir.mkdir(parents=True, exist_ok=True)
        if storage_mode == "sidecar":
            torch.save(
                {
                    "material_id": mid,
                    "Hon0": hon0,
                    "Hoff0": hoff0,
                    "one_step_source": source,
                    "one_step_target": Path(matrix_file).stem,
                },
                out_path,
            )
            h0_abs_sum = float(hon0.abs().sum() + hoff0.abs().sum())
            delta_meanabs = ""
        else:
            graph.Hon0 = hon0
            graph.Hoff0 = hoff0
            hamiltonian0 = torch.cat([hon0, hoff0], dim=0)
            if storage_mode == "full":
                graph.hamiltonian0 = hamiltonian0
                graph.delta_hamiltonian = graph.hamiltonian - hamiltonian0
                delta_meanabs = float(graph.delta_hamiltonian.abs().mean())
            else:
                if hasattr(graph, "hamiltonian0"):
                    del graph.hamiltonian0
                if hasattr(graph, "delta_hamiltonian"):
                    del graph.delta_hamiltonian
                delta_meanabs = ""
            graph.one_step_source = source
            graph.one_step_target = Path(matrix_file).stem
            torch.save(graph, out_path)
            h0_abs_sum = float(hamiltonian0.abs().sum())
        row.update(
            ok=True,
            source=source,
            one_step_blocks=len(blocks),
            missing_blocks=missing_blocks,
            storage_mode=storage_mode,
            h0_abs_sum=h0_abs_sum,
            delta_meanabs=delta_meanabs,
        )
    except Exception as exc:  # noqa: BLE001
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row


def load_shard_index(path: Path | None) -> dict[str, dict[str, str]] | None:
    if path is None:
        return None
    raw = json.loads(path.read_text())
    return {material_id(key): {"shard": value["shard"], "member": value["member"]} for key, value in raw.items()}


def convert_grouped_by_shard(
    mids: list[str],
    graph_root: Path,
    matrix_root: Path,
    one_step_root: Path,
    shard_paths: list[Path],
    shard_index: dict[str, dict[str, str]],
    matrix_file: str,
    out_dir: Path,
    symmetrize: bool,
    overwrite: bool,
    skip_existing: bool,
    storage_mode: str,
    num_workers: int,
    worker_id: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    by_shard: dict[str, list[str]] = {}
    fallback: list[str] = []
    for mid in mids:
        rec = shard_index.get(mid)
        if rec is None:
            fallback.append(mid)
        else:
            by_shard.setdefault(rec["shard"], []).append(mid)

    shard_names = [
        shard_name
        for shard_idx, shard_name in enumerate(sorted(by_shard))
        if shard_idx % num_workers == worker_id
    ]
    for shard_name in shard_names:
        mids_in_shard = by_shard[shard_name]
        wanted = {shard_index[mid]["member"]: mid for mid in mids_in_shard}
        seen: set[str] = set()
        rows_before = len(rows)
        with tarfile.open(shard_name, "r:gz") as tf:
            for tar_member in tf:
                member = tar_member.name
                if member not in wanted:
                    continue
                mid = wanted[member]
                try:
                    fh = tf.extractfile(tar_member)
                    if fh is None:
                        raise FileNotFoundError(f"{shard_name}:{member}")
                    payload_source = (fh.read(), f"{shard_name}:{member}")
                    seen.add(member)
                    rows.append(
                        convert_one(
                            mid,
                            graph_root,
                            matrix_root,
                            one_step_root,
                            shard_paths,
                            shard_index,
                            matrix_file,
                            out_dir,
                            symmetrize=symmetrize,
                            overwrite=overwrite,
                            skip_existing=skip_existing,
                            storage_mode=storage_mode,
                            payload_source=payload_source,
                        )
                    )
                except Exception as exc:  # noqa: BLE001
                    rows.append(
                        {
                            "material_id": mid,
                            "ok": False,
                            "pt": str(out_dir / f"{mid}.pt"),
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
        for member in sorted(set(wanted) - seen):
            mid = wanted[member]
            rows.append(
                {
                    "material_id": mid,
                    "ok": False,
                    "pt": str(out_dir / f"{mid}.pt"),
                    "error": f"FileNotFoundError: {shard_name}:{member}",
                }
            )
        done_rows = rows[rows_before:]
        print(
            json.dumps(
                {
                    "event": "shard_done",
                    "shard": shard_name,
                    "requested": len(wanted),
                    "rows": len(done_rows),
                    "ok": sum(bool(row["ok"]) for row in done_rows),
                    "failed": sum(not bool(row["ok"]) for row in done_rows),
                    "out_dir": str(out_dir),
                },
                sort_keys=True,
            ),
            flush=True,
        )

    for mid in fallback:
        rows.append(
            convert_one(
                mid,
                graph_root,
                matrix_root,
                one_step_root,
                shard_paths,
                shard_index=None,
                matrix_file=matrix_file,
                out_dir=out_dir,
                symmetrize=symmetrize,
                overwrite=overwrite,
                skip_existing=skip_existing,
                storage_mode=storage_mode,
            )
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph-root", required=True)
    parser.add_argument("--matrix-root", required=True)
    parser.add_argument("--one-step-root", required=True, help="Raw one-step root or a directory containing shard_*.tar.gz")
    parser.add_argument("--matrix-file", default="output_HR0.npz")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--sample-list", type=Path)
    parser.add_argument("--sample-id")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--index-json", type=Path)
    parser.add_argument("--group-by-shard", action="store_true")
    parser.add_argument(
        "--storage-mode",
        choices=["full", "input-only", "sidecar"],
        default="full",
        help="full stores hamiltonian0 and delta_hamiltonian; input-only stores only Hon0/Hoff0 in copied graphs; sidecar stores only one-step tensors.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--worker-id", type=int, default=0)
    parser.add_argument("--no-symmetrize", action="store_true")
    args = parser.parse_args()
    if args.num_workers < 1:
        raise ValueError("--num-workers must be >= 1")
    if not 0 <= args.worker_id < args.num_workers:
        raise ValueError("--worker-id must satisfy 0 <= worker-id < num-workers")

    one_step_root = Path(args.one_step_root)
    shard_dir = one_step_root / "shards" if (one_step_root / "shards").is_dir() else one_step_root
    shard_paths = sorted(shard_dir.glob("shard_*.tar.gz"))

    mids = load_sample_ids(args.sample_list, args.sample_id, args.limit)
    out_dir = Path(args.out_dir)
    shard_index = load_shard_index(args.index_json)
    graph_root = Path(args.graph_root)
    matrix_root = Path(args.matrix_root)
    if args.group_by_shard:
        if shard_index is None:
            raise ValueError("--group-by-shard requires --index-json")
        rows = convert_grouped_by_shard(
            mids,
            graph_root,
            matrix_root,
            one_step_root,
            shard_paths,
            shard_index,
            args.matrix_file,
            out_dir,
            symmetrize=not args.no_symmetrize,
            overwrite=args.overwrite,
            skip_existing=args.skip_existing,
            storage_mode=args.storage_mode,
            num_workers=args.num_workers,
            worker_id=args.worker_id,
        )
    else:
        rows = [
            convert_one(
                mid,
                graph_root,
                matrix_root,
                one_step_root,
                shard_paths,
                shard_index,
                args.matrix_file,
                out_dir,
                symmetrize=not args.no_symmetrize,
                overwrite=args.overwrite,
                skip_existing=args.skip_existing,
                storage_mode=args.storage_mode,
            )
            for mid in mids
        ]

    worker_suffix = "" if args.num_workers == 1 else f".worker{args.worker_id:03d}-of-{args.num_workers:03d}"
    manifest = out_dir / f"manifest{worker_suffix}.csv"
    fieldnames = sorted({key for row in rows for key in row})
    with manifest.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "total": len(rows),
        "ok": sum(bool(row["ok"]) for row in rows),
        "failed": sum(not bool(row["ok"]) for row in rows),
        "manifest": str(manifest),
        "out_dir": str(out_dir),
    }
    summary.update(num_workers=args.num_workers, worker_id=args.worker_id)
    (out_dir / f"summary{worker_suffix}.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
