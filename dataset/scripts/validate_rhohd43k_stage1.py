#!/usr/bin/env python3
"""Validate rhoHD-43K Stage-1 archives and cube-free restart reconstruction."""

from __future__ import annotations

import argparse
import csv
import json
import math
import tarfile
from pathlib import Path
from typing import Any

import numpy as np

from prepare_hcd_restart_density_dataset import (
    CUBE_SUFFIXES,
    parse_cube_metadata,
    parse_restart_rhog,
    read_tar_member,
    rhog_to_cube_density_raw,
)


RESTART_SUFFIX = "OUT.Scf-Spinoff-H/Scf-Spinoff-H-CHARGE-DENSITY.restart"


def material_id(path_or_name: str | Path) -> str:
    name = Path(path_or_name).name
    return name[:-7] if name.endswith(".tar.gz") else Path(name).stem


def stage1_member(tf: tarfile.TarFile, mid: str, suffix: str) -> bytes:
    preferred = f"{mid}/{suffix}"
    try:
        info = tf.getmember(preferred)
    except KeyError:
        matches = [m for m in tf.getmembers() if m.name.endswith("/" + suffix)]
        if not matches:
            raise FileNotFoundError(suffix)
        info = matches[0]
    handle = tf.extractfile(info)
    if handle is None:
        raise FileNotFoundError(info.name)
    return handle.read()


def validate_one(stage1_tar: Path, hcd_dir: Path) -> dict[str, Any]:
    mid = material_id(stage1_tar)
    row: dict[str, Any] = {"material_id": mid, "status": "error", "error": ""}
    try:
        with tarfile.open(stage1_tar, "r:gz") as tf:
            names = tf.getnames()
            if any(name.endswith("/chg.cube") for name in names):
                raise ValueError("stage1 archive still contains a cube density body")
            restart = stage1_member(tf, mid, RESTART_SUFFIX)
            grid = json.loads(stage1_member(tf, mid, "OUT.Scf-Spinoff-H/charge_grid.json"))
            header = stage1_member(tf, mid, "OUT.Scf-Spinoff-H/chg.cube.header")
        original_tar = hcd_dir / f"{mid}.tar.gz"
        _, cube_bytes = read_tar_member(original_tar, mid, CUBE_SUFFIXES)
        _, cube_raw, atoms, _ = parse_cube_metadata(cube_bytes)
        shape = tuple(int(x) for x in grid["grid_shape"])
        if shape != tuple(cube_raw.shape):
            raise ValueError(f"grid mismatch: stage1={shape}, cube={cube_raw.shape}")
        if len(header.decode().splitlines()) != 6 + len(atoms):
            raise ValueError("stored cube header length does not match atom count")
        parsed = parse_restart_rhog(restart)
        reconstructed = rhog_to_cube_density_raw(parsed, shape)
        rel_l2 = float(np.linalg.norm(reconstructed - cube_raw) / np.linalg.norm(cube_raw))
        mae_raw = float(np.mean(np.abs(reconstructed - cube_raw)))
        row.update(
            status="ok",
            natoms=len(atoms),
            grid_shape="x".join(str(x) for x in shape),
            npwtot=int(parsed["npwtot"]),
            restart_vs_printed_cube_rel_l2=rel_l2,
            restart_vs_printed_cube_mae_raw=mae_raw,
            restart_density_finite=bool(np.isfinite(reconstructed).all()),
            restart_density_min_raw=float(reconstructed.min()),
            restart_density_max_raw=float(reconstructed.max()),
        )
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage1-dir", type=Path, required=True)
    parser.add_argument("--hcd-dir", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    args = parser.parse_args()

    rows = [validate_one(path, args.hcd_dir) for path in sorted(args.stage1_dir.glob("*.tar.gz"))]
    fields = [
        "material_id",
        "status",
        "natoms",
        "grid_shape",
        "npwtot",
        "restart_vs_printed_cube_rel_l2",
        "restart_vs_printed_cube_mae_raw",
        "restart_density_finite",
        "restart_density_min_raw",
        "restart_density_max_raw",
        "error",
    ]
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(json.dumps(row, sort_keys=True))
    return 0 if rows and all(row["status"] == "ok" for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
