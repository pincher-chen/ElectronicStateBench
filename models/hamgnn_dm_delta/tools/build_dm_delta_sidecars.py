#!/usr/bin/env python3
"""Build D1 sidecars for standalone HamGNN-DM-delta training.

This module intentionally contains its own ABACUS NPZ parsing, R-space
symmetrization, orbital packing, and shard traversal.  It does not import the
H/NextHAM data-preparation scripts.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import tarfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch


NAO_MAX = 40


def material_id(value: str) -> str:
    return Path(value.strip()).stem


def parse_key(value: str) -> tuple[int, int, int, int, int] | None:
    # Native ABACUS NPZ convention: mat_i_j_Rx_Ry_Rz with zero-based atoms.
    if value.startswith("mat_"):
        parts = value.split("_")
        if len(parts) != 6:
            return None
        i, j, rx, ry, rz = (int(item) for item in parts[1:])
        return rx, ry, rz, i + 1, j + 1
    try:
        parsed = tuple(int(item) for item in json.loads(value))
    except (ValueError, TypeError, json.JSONDecodeError):
        return None
    return parsed if len(parsed) == 5 else None


def symmetrized_blocks(payload: bytes) -> dict[tuple[int, int, int, int, int], np.ndarray]:
    with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
        blocks = {key: np.asarray(archive[key], dtype=np.float32) for key in archive.files if parse_key(key) is not None}
    parsed = {parse_key(key): value for key, value in blocks.items()}
    assert all(key is not None for key in parsed)
    output = dict(parsed)
    for (rx, ry, rz, i, j), block in parsed.items():
        output.setdefault((-rx, -ry, -rz, j, i), block.T.copy())
    return output


def pack(block: np.ndarray, rows: list[int], cols: list[int]) -> np.ndarray:
    expected = (len(rows), len(cols))
    if block.shape != expected:
        raise ValueError(f"ABACUS block shape {block.shape} != basis shape {expected}")
    result = np.zeros((NAO_MAX, NAO_MAX), dtype=np.float32)
    result[np.ix_(rows, cols)] = block
    return result.reshape(-1)


def load_ids(paths: list[Path]) -> list[str]:
    seen: set[str] = set()
    values: list[str] = []
    for path in paths:
        for line in path.read_text().splitlines():
            mid = material_id(line)
            if mid and mid not in seen:
                values.append(mid)
                seen.add(mid)
    return values


def build_one(mid: str, graph_root: Path, basis_by_z: dict[int, list[int]], payload: bytes, source: str, out_dir: Path) -> dict[str, object]:
    graph = torch.load(graph_root / f"{mid}.pt", map_location="cpu", weights_only=False)
    blocks = symmetrized_blocks(payload)
    z = [int(value) for value in graph.z.tolist()]
    basis = [basis_by_z[value] for value in z]
    onsite = []
    missing = 0
    for idx, slots in enumerate(basis, start=1):
        block = blocks.get((0, 0, 0, idx, idx))
        if block is None:
            missing += 1
            onsite.append(np.zeros(NAO_MAX * NAO_MAX, dtype=np.float32))
        else:
            onsite.append(pack(block, slots, slots))
    offsite = []
    edge_index = graph.edge_index.detach().cpu().numpy()
    shifts = graph.cell_shift.detach().cpu().numpy()
    for edge_idx in range(edge_index.shape[1]):
        i, j = int(edge_index[0, edge_idx]) + 1, int(edge_index[1, edge_idx]) + 1
        rx, ry, rz = (int(value) for value in shifts[edge_idx].tolist())
        block = blocks.get((rx, ry, rz, i, j))
        if block is None:
            missing += 1
            offsite.append(np.zeros(NAO_MAX * NAO_MAX, dtype=np.float32))
        else:
            offsite.append(pack(block, basis[i - 1], basis[j - 1]))
    hon0 = torch.as_tensor(np.stack(onsite), dtype=torch.float32)
    hoff0 = torch.as_tensor(np.stack(offsite), dtype=torch.float32)
    if missing:
        raise ValueError(f"{mid}: fixed D1 is incomplete; missing {missing} graph-required R-space blocks")
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"material_id": mid, "Hon0": hon0, "Hoff0": hoff0, "one_step_source": source, "one_step_target": "output_DM0"}, out_dir / f"{mid}.pt")
    return {"material_id": mid, "ok": True, "missing_blocks": 0, "sidecar_bytes": (out_dir / f"{mid}.pt").stat().st_size, "source": source}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph-root", type=Path, required=True)
    parser.add_argument("--basis-def", type=Path, required=True)
    parser.add_argument("--ids-file", type=Path, action="append", required=True)
    parser.add_argument("--index-json", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--worker-id", type=int, default=0)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.worker_id < args.workers:
        raise ValueError("worker-id must be in [0, workers)")

    basis_raw = json.loads(args.basis_def.read_text()).get("basis_def")
    basis_by_z = {int(key): [int(value) for value in values] for key, values in basis_raw.items()}
    index = json.loads(args.index_json.read_text())
    requested = load_ids(args.ids_file)
    by_shard: dict[str, list[str]] = defaultdict(list)
    rows: list[dict[str, object]] = []
    for mid in requested:
        if (args.out_dir / f"{mid}.pt").is_file() and args.skip_existing:
            rows.append({"material_id": mid, "ok": True, "skipped": True})
        elif mid not in index:
            rows.append({"material_id": mid, "ok": False, "error": "missing one-step DM index entry"})
        else:
            by_shard[index[mid]["shard"]].append(mid)

    for shard_idx, shard_name in enumerate(sorted(by_shard)):
        if shard_idx % args.workers != args.worker_id:
            continue
        wanted = {index[mid]["member"]: mid for mid in by_shard[shard_name]}
        found: set[str] = set()
        with tarfile.open(shard_name, "r:gz") as archive:
            for member in archive:
                mid = wanted.get(member.name)
                if mid is None:
                    continue
                found.add(member.name)
                try:
                    handle = archive.extractfile(member)
                    if handle is None:
                        raise FileNotFoundError(member.name)
                    rows.append(build_one(mid, args.graph_root, basis_by_z, handle.read(), f"{shard_name}:{member.name}", args.out_dir))
                except Exception as exc:  # noqa: BLE001
                    rows.append({"material_id": mid, "ok": False, "error": f"{type(exc).__name__}: {exc}"})
        for member, mid in wanted.items():
            if member not in found:
                rows.append({"material_id": mid, "ok": False, "error": f"missing archive member: {member}"})
        print(json.dumps({"shard": shard_name, "requested": len(wanted), "worker": args.worker_id}), flush=True)

    suffix = "" if args.workers == 1 else f".worker{args.worker_id:03d}-of-{args.workers:03d}"
    fieldnames = sorted({key for row in rows for key in row})
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / f"manifest{suffix}.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"total": len(rows), "ok": sum(bool(row.get("ok")) for row in rows), "worker": args.worker_id}), flush=True)


if __name__ == "__main__":
    main()
