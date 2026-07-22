#!/usr/bin/env python3
"""Build deterministic rhoHD-43K Stage-1 sample archives without cube bodies.

The source HCD archive is preserved unchanged.  Each output archive combines
the native converged H, overlap, DM, charge restart and structure files, plus
the exact cube header and a compact JSON representation of its FFT-grid
metadata.  Density values from the low-precision printed cube are deliberately
not copied.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import tarfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any


H_MEMBER = "output_HR0.npz"
S_MEMBER = "output_SR.npz"
DM_MEMBER = "output_DM0.npz"
CUBE_MEMBER = "OUT.Scf-Spinoff-H/chg.cube"
STRU_MEMBER = "OUT.Scf-Spinoff-H/STRU.cif"
RESTART_MEMBER = "OUT.Scf-Spinoff-H/Scf-Spinoff-H-CHARGE-DENSITY.restart"


def material_id(path_or_name: str | Path) -> str:
    name = Path(path_or_name).name
    return name[:-7] if name.endswith(".tar.gz") else Path(name).stem


def parse_cube_header(header: bytes) -> dict[str, Any]:
    lines = header.decode("utf-8", errors="strict").splitlines()
    if len(lines) < 6:
        raise ValueError("cube header has fewer than six lines")
    origin_fields = lines[2].split()
    natoms_signed = int(origin_fields[0])
    natoms = abs(natoms_signed)
    if len(lines) != 6 + natoms:
        raise ValueError(f"cube header has {len(lines)} lines, expected {6 + natoms}")
    grid_shape: list[int] = []
    voxel_vectors_bohr: list[list[float]] = []
    for line in lines[3:6]:
        fields = line.split()
        grid_shape.append(abs(int(fields[0])))
        voxel_vectors_bohr.append([float(x) for x in fields[1:4]])
    atoms = []
    for line in lines[6:]:
        fields = line.split()
        atoms.append(
            {
                "atomic_number": int(fields[0]),
                "header_charge": float(fields[1]),
                "position_bohr": [float(x) for x in fields[2:5]],
            }
        )
    return {
        "schema": "rhoHD-43K.charge-grid.v1",
        "cube_density_values_included": False,
        "natoms": natoms,
        "natoms_signed": natoms_signed,
        "origin_bohr": [float(x) for x in origin_fields[1:4]],
        "grid_shape": grid_shape,
        "voxel_vectors_bohr": voxel_vectors_bohr,
        "atoms": atoms,
        "comments": lines[:2],
    }


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_hcd_payload(path: Path, mid: str) -> tuple[bytes, bytes, bytes]:
    """Read H, S and only the cube header without scanning the cube body."""
    h = s = cube_header = None
    with tarfile.open(path, "r|gz") as tf:
        for info in tf:
            suffix = info.name.split(f"{mid}/", 1)[-1]
            handle = tf.extractfile(info)
            if handle is None:
                continue
            if suffix == H_MEMBER:
                h = handle.read()
            elif suffix == S_MEMBER:
                s = handle.read()
            elif suffix == CUBE_MEMBER:
                lines = [handle.readline(), handle.readline(), handle.readline()]
                if any(not line for line in lines):
                    raise ValueError(f"truncated cube header in {path}")
                natoms = abs(int(lines[2].split()[0]))
                for _ in range(3 + natoms):
                    line = handle.readline()
                    if not line:
                        raise ValueError(f"truncated cube header in {path}")
                    lines.append(line)
                cube_header = b"".join(lines)
                break
    if h is None or s is None or cube_header is None:
        raise FileNotFoundError(f"missing H/S/cube header in {path}")
    return h, s, cube_header


def read_stream_members(path: Path, mid: str, suffixes: set[str]) -> dict[str, bytes]:
    result: dict[str, bytes] = {}
    with tarfile.open(path, "r|gz") as tf:
        for info in tf:
            suffix = info.name.split(f"{mid}/", 1)[-1]
            if suffix not in suffixes:
                continue
            handle = tf.extractfile(info)
            if handle is None:
                raise FileNotFoundError(info.name)
            result[suffix] = handle.read()
            if result.keys() >= suffixes:
                break
    missing = suffixes - result.keys()
    if missing:
        raise FileNotFoundError(f"missing {sorted(missing)} in {path}")
    return result


def tar_info(name: str, size: int) -> tarfile.TarInfo:
    info = tarfile.TarInfo(name=name)
    info.size = size
    info.mtime = 0
    info.mode = 0o644
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    return info


def add_bytes(tf: tarfile.TarFile, name: str, data: bytes) -> None:
    tf.addfile(tar_info(name, len(data)), io.BytesIO(data))


def write_deterministic_tar_gz(path: Path, members: list[tuple[str, bytes]], compresslevel: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".partial")
    with partial.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=compresslevel, mtime=0) as gz:
            with tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tf:
                for name, data in members:
                    add_bytes(tf, name, data)
    partial.replace(path)


def convert_one(job: tuple[str, str, str, str, str, str, bool, int]) -> dict[str, Any]:
    mid, hcd_dir_s, dm_dir_s, charge_dir_s, repair_dir_s, out_dir_s, overwrite, compresslevel = job
    hcd_tar = Path(hcd_dir_s) / f"{mid}.tar.gz"
    dm_tar = Path(dm_dir_s) / f"{mid}.tar.gz"
    charge_tar = Path(charge_dir_s) / f"{mid}.tar.gz"
    if repair_dir_s:
        repair_tar = Path(repair_dir_s) / f"{mid}.tar.gz"
        if repair_tar.is_file():
            charge_tar = repair_tar
    out_path = Path(out_dir_s) / f"{mid}.tar.gz"
    row: dict[str, Any] = {
        "material_id": mid,
        "output": str(out_path),
        "status": "error",
        "error": "",
    }
    try:
        if out_path.exists() and not overwrite:
            row.update(status="exists", output_bytes=out_path.stat().st_size)
            return row
        for source in (hcd_tar, dm_tar, charge_tar):
            if not source.is_file():
                raise FileNotFoundError(source)
        h, s, cube_header = read_hcd_payload(hcd_tar, mid)
        dm = read_stream_members(dm_tar, mid, {DM_MEMBER})[DM_MEMBER]
        charge_payload = read_stream_members(charge_tar, mid, {RESTART_MEMBER, STRU_MEMBER})
        restart = charge_payload[RESTART_MEMBER]
        stru = charge_payload[STRU_MEMBER]

        grid = parse_cube_header(cube_header)
        grid_bytes = (json.dumps(grid, indent=2, sort_keys=True) + "\n").encode()
        payload_hashes = {
            H_MEMBER: sha256(h),
            S_MEMBER: sha256(s),
            DM_MEMBER: sha256(dm),
            RESTART_MEMBER: sha256(restart),
            STRU_MEMBER: sha256(stru),
            "OUT.Scf-Spinoff-H/chg.cube.header": sha256(cube_header),
            "OUT.Scf-Spinoff-H/charge_grid.json": sha256(grid_bytes),
        }
        provenance = {
            "schema": "rhoHD-43K.stage1-sample.v1",
            "material_id": mid,
            "cube_density_values_included": False,
            "source_archives": {
                "HCD": str(hcd_tar),
                "HCD_DM": str(dm_tar),
                "HCD_C": str(charge_tar),
            },
            "payload_sha256": payload_hashes,
        }
        provenance_bytes = (json.dumps(provenance, indent=2, sort_keys=True) + "\n").encode()
        prefix = f"{mid}/"
        members = [
            (prefix + H_MEMBER, h),
            (prefix + S_MEMBER, s),
            (prefix + DM_MEMBER, dm),
            (prefix + RESTART_MEMBER, restart),
            (prefix + STRU_MEMBER, stru),
            (prefix + "OUT.Scf-Spinoff-H/chg.cube.header", cube_header),
            (prefix + "OUT.Scf-Spinoff-H/charge_grid.json", grid_bytes),
            (prefix + "provenance.json", provenance_bytes),
        ]
        write_deterministic_tar_gz(out_path, members, compresslevel)
        source_bytes = hcd_tar.stat().st_size + dm_tar.stat().st_size + charge_tar.stat().st_size
        row.update(
            status="ok",
            output_bytes=out_path.stat().st_size,
            source_bytes=source_bytes,
            hcd_bytes=hcd_tar.stat().st_size,
            dm_bytes=dm_tar.stat().st_size,
            charge_bytes=charge_tar.stat().st_size,
            grid_shape="x".join(str(x) for x in grid["grid_shape"]),
            natoms=grid["natoms"],
            output_sha256=sha256_file(out_path),
        )
    except Exception as exc:  # keep full-batch manifest complete
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row


def load_ids(path: Path | None, hcd_dir: Path) -> list[str]:
    if path is None:
        return sorted(material_id(p) for p in hcd_dir.glob("*.tar.gz"))
    values = []
    for line in path.read_text().splitlines():
        value = line.strip()
        if value:
            values.append(material_id(value))
    return values


def write_manifest(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = [
        "material_id",
        "status",
        "output",
        "output_bytes",
        "source_bytes",
        "hcd_bytes",
        "dm_bytes",
        "charge_bytes",
        "grid_shape",
        "natoms",
        "output_sha256",
        "error",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".partial")
    with partial.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda row: row["material_id"]))
    partial.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hcd-dir", type=Path, required=True)
    parser.add_argument("--dm-dir", type=Path, required=True)
    parser.add_argument("--charge-dir", type=Path, required=True)
    parser.add_argument(
        "--charge-repair-dir",
        type=Path,
        help="Optional non-overwriting overlay containing repaired HCD_C archives",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--ids-file", type=Path)
    parser.add_argument("--workers", type=int, default=min(32, os.cpu_count() or 1))
    parser.add_argument("--compresslevel", type=int, default=1, choices=range(1, 10))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    ids = load_ids(args.ids_file, args.hcd_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    jobs = [
        (
            mid,
            str(args.hcd_dir),
            str(args.dm_dir),
            str(args.charge_dir),
            str(args.charge_repair_dir) if args.charge_repair_dir else "",
            str(args.output_dir),
            args.overwrite,
            args.compresslevel,
        )
        for mid in ids
    ]
    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(convert_one, job): job[0] for job in jobs}
        for index, future in enumerate(as_completed(futures), start=1):
            row = future.result()
            rows.append(row)
            print(f"[{index}/{len(jobs)}] {row['material_id']} {row['status']} {row.get('error', '')}", flush=True)
    write_manifest(args.output_dir.parent / "manifest.csv", rows)
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    summary = {
        "schema": "rhoHD-43K.stage1-manifest.v1",
        "sample_count": len(rows),
        "status_counts": counts,
        "cube_density_values_included": False,
        "workers": args.workers,
        "compresslevel": args.compresslevel,
    }
    (args.output_dir.parent / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, sort_keys=True))
    return 0 if not counts.get("error") else 1


if __name__ == "__main__":
    raise SystemExit(main())
