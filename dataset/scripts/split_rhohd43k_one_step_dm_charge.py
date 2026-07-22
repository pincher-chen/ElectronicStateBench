#!/usr/bin/env python3
"""Split combined one-step DM/charge shards with full restart validation.

Every input payload is copied byte-for-byte into exactly one deterministic
output archive. Charge restarts are parsed while streaming and must use the
ABACUS little-endian float64/complex128 record layout with no trailing bytes.
Per-member SHA-256 hashes provide an auditable mapping from the combined source
to the two physical output datasets.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import struct
import tarfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np


DM_SUFFIX = "/OUT.Scf-Spinoff-H-One/output_DM0.npz"
CHARGE_SUFFIX = "/OUT.Scf-Spinoff-H-One/Scf-Spinoff-H-One-CHARGE-DENSITY.restart"


def validate_restart(data: bytes) -> dict[str, Any]:
    """Validate ABACUS rho(G) restart records and their stored precision."""
    if len(data) < 116:
        raise ValueError(f"restart is too short: {len(data)} bytes")
    header, gamma_only, npwtot, nspin, header_end = struct.unpack_from("<5i", data, 0)
    if header != 3 or header_end != 3 or npwtot <= 0 or nspin <= 0:
        raise ValueError(
            f"invalid header: marker={header}/{header_end}, npwtot={npwtot}, nspin={nspin}"
        )

    offset = 20
    reciprocal_marker = struct.unpack_from("<i", data, offset)[0]
    offset += 4
    if reciprocal_marker != 9:
        raise ValueError(f"invalid reciprocal marker: {reciprocal_marker}")
    reciprocal = np.frombuffer(data, dtype="<f8", count=9, offset=offset)
    offset += 9 * 8
    if not np.isfinite(reciprocal).all():
        raise ValueError("non-finite float64 reciprocal-lattice value")
    if struct.unpack_from("<i", data, offset)[0] != reciprocal_marker:
        raise ValueError("mismatched reciprocal-lattice record marker")
    offset += 4

    miller_marker = struct.unpack_from("<i", data, offset)[0]
    offset += 4
    if miller_marker != 3 * npwtot:
        raise ValueError(f"invalid Miller marker: {miller_marker} != {3 * npwtot}")
    offset += 3 * npwtot * 4
    if offset + 4 > len(data) or struct.unpack_from("<i", data, offset)[0] != miller_marker:
        raise ValueError("mismatched Miller-index record marker")
    offset += 4

    rhog_finite = True
    for _ in range(nspin):
        if offset + 4 > len(data):
            raise ValueError("truncated rho(G) record marker")
        rhog_marker = struct.unpack_from("<i", data, offset)[0]
        offset += 4
        if rhog_marker != npwtot:
            raise ValueError(f"invalid rho(G) marker: {rhog_marker} != {npwtot}")
        byte_count = npwtot * 16
        if offset + byte_count + 4 > len(data):
            raise ValueError("truncated complex128 rho(G) payload")
        values = np.frombuffer(data, dtype="<c16", count=npwtot, offset=offset)
        rhog_finite = rhog_finite and bool(
            np.isfinite(values.real).all() and np.isfinite(values.imag).all()
        )
        offset += byte_count
        if struct.unpack_from("<i", data, offset)[0] != rhog_marker:
            raise ValueError("mismatched rho(G) record marker")
        offset += 4
    if not rhog_finite:
        raise ValueError("non-finite complex128 rho(G) value")
    if offset != len(data):
        raise ValueError(f"unexpected trailing bytes: parsed={offset}, file={len(data)}")

    expected_bytes = 108 + 12 * npwtot + nspin * (8 + 16 * npwtot)
    if expected_bytes != len(data):
        raise ValueError(f"record-size mismatch: expected={expected_bytes}, file={len(data)}")
    return {
        "gamma_only": gamma_only,
        "npwtot": npwtot,
        "nspin": nspin,
        "reciprocal_dtype": "<f8",
        "rhog_dtype": "<c16",
        "file_bytes": len(data),
    }


def clean_info(name: str, size: int) -> tarfile.TarInfo:
    info = tarfile.TarInfo(name)
    info.size = size
    info.mode = 0o644
    info.mtime = 0
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    return info


def open_output(path: Path, compresslevel: int):
    partial = path.with_suffix(path.suffix + ".partial")
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = partial.open("wb")
    gz = gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=compresslevel, mtime=0)
    tf = tarfile.open(fileobj=gz, mode="w|", format=tarfile.PAX_FORMAT)
    return partial, raw, gz, tf


def close_output(handles: tuple[Path, Any, Any, tarfile.TarFile], final: Path) -> None:
    partial, raw, gz, tf = handles
    tf.close()
    gz.close()
    raw.close()
    partial.replace(final)


def split_one(job: tuple[str, str, str, str, int, bool]) -> dict[str, Any]:
    source_s, dm_out_s, charge_out_s, record_s, compresslevel, resume = job
    source = Path(source_s)
    dm_out = Path(dm_out_s)
    charge_out = Path(charge_out_s)
    record = Path(record_s)
    if resume and dm_out.is_file() and charge_out.is_file() and record.is_file():
        return json.loads(record.read_text())
    for path in (dm_out, charge_out):
        if path.exists():
            raise FileExistsError(f"refusing incomplete/unspecified overwrite: {path}")

    dm_handles = open_output(dm_out, compresslevel)
    charge_handles = open_output(charge_out, compresslevel)
    dm_rows: list[dict[str, Any]] = []
    charge_rows: list[dict[str, Any]] = []
    dm_ids: set[str] = set()
    charge_ids: set[str] = set()
    try:
        with tarfile.open(source, "r|gz") as src:
            for info in src:
                if not info.isfile():
                    continue
                handle = src.extractfile(info)
                if handle is None:
                    raise FileNotFoundError(info.name)
                data = handle.read()
                digest = hashlib.sha256(data).hexdigest()
                material_id = info.name.split("/", 1)[0]
                base_row = {
                    "source_shard": source.name,
                    "material_id": material_id,
                    "member": info.name,
                    "payload_bytes": len(data),
                    "payload_sha256": digest,
                }
                if info.name.endswith(DM_SUFFIX):
                    dm_handles[3].addfile(clean_info(info.name, len(data)), io.BytesIO(data))
                    dm_ids.add(material_id)
                    dm_rows.append(base_row)
                elif info.name.endswith(CHARGE_SUFFIX):
                    precision = validate_restart(data)
                    charge_handles[3].addfile(clean_info(info.name, len(data)), io.BytesIO(data))
                    charge_ids.add(material_id)
                    charge_rows.append({**base_row, **precision})
                else:
                    raise ValueError(f"unexpected file member in {source}: {info.name}")
        if not dm_ids or dm_ids != charge_ids:
            raise ValueError(
                f"unpaired members in {source}: dm={len(dm_ids)}, charge={len(charge_ids)}, "
                f"dm_only={sorted(dm_ids-charge_ids)[:5]}, charge_only={sorted(charge_ids-dm_ids)[:5]}"
            )
        close_output(dm_handles, dm_out)
        close_output(charge_handles, charge_out)
    except Exception:
        for handles in (dm_handles, charge_handles):
            try:
                handles[3].close()
                handles[2].close()
                handles[1].close()
            except Exception:
                pass
        raise

    result = {
        "source_shard": source.name,
        "source_bytes": source.stat().st_size,
        "samples": len(dm_ids),
        "dm_output": str(dm_out),
        "dm_output_bytes": dm_out.stat().st_size,
        "charge_output": str(charge_out),
        "charge_output_bytes": charge_out.stat().st_size,
        "dm_rows": dm_rows,
        "charge_rows": charge_rows,
    }
    record.parent.mkdir(parents=True, exist_ok=True)
    record_partial = record.with_suffix(record.suffix + ".partial")
    record_partial.write_text(json.dumps(result, sort_keys=True) + "\n")
    record_partial.replace(record)
    return result


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    partial = path.with_suffix(path.suffix + ".partial")
    with partial.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    partial.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--dm-root", type=Path, required=True)
    parser.add_argument("--charge-root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--compresslevel", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    shards = sorted((args.source_root / "shards").glob("shard_*.tar.gz"))
    if args.limit:
        shards = shards[: args.limit]
    if not shards:
        raise FileNotFoundError(f"no source shards under {args.source_root / 'shards'}")
    dm_shards = args.dm_root / "shards"
    charge_shards = args.charge_root / "shards"
    records = args.dm_root / "split_records"
    jobs = [
        (
            str(source),
            str(dm_shards / source.name),
            str(charge_shards / source.name),
            str(records / f"{source.stem}.json"),
            args.compresslevel,
            args.resume,
        )
        for source in shards
    ]

    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(split_one, job): Path(job[0]).name for job in jobs}
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(
                json.dumps(
                    {
                        "source_shard": result["source_shard"],
                        "samples": result["samples"],
                        "dm_output_bytes": result["dm_output_bytes"],
                        "charge_output_bytes": result["charge_output_bytes"],
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
    results.sort(key=lambda row: row["source_shard"])
    dm_rows = [item for result in results for item in result["dm_rows"]]
    charge_rows = [item for result in results for item in result["charge_rows"]]
    dm_rows.sort(key=lambda row: (row["source_shard"], row["material_id"]))
    charge_rows.sort(key=lambda row: (row["source_shard"], row["material_id"]))
    write_csv(
        args.dm_root / "member_manifest.csv",
        dm_rows,
        ["source_shard", "material_id", "member", "payload_bytes", "payload_sha256"],
    )
    write_csv(
        args.charge_root / "member_manifest.csv",
        charge_rows,
        [
            "source_shard",
            "material_id",
            "member",
            "payload_bytes",
            "payload_sha256",
            "gamma_only",
            "npwtot",
            "nspin",
            "reciprocal_dtype",
            "rhog_dtype",
            "file_bytes",
        ],
    )
    summary = {
        "schema": "rhoHD-43K.one-step-split.v1",
        "source_root": str(args.source_root),
        "source_shards": len(results),
        "samples": len(dm_rows),
        "dm_members": len(dm_rows),
        "charge_members": len(charge_rows),
        "charge_restart_precision": {
            "reciprocal_lattice": "little-endian IEEE-754 float64 (<f8)",
            "rho_g": "little-endian complex128 (<c16; two float64 components)",
        },
        "source_bytes": sum(row["source_bytes"] for row in results),
        "dm_output_bytes": sum(row["dm_output_bytes"] for row in results),
        "charge_output_bytes": sum(row["charge_output_bytes"] for row in results),
    }
    for root in (args.dm_root, args.charge_root):
        partial = root / "split_summary.json.partial"
        partial.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        partial.replace(root / "split_summary.json")
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
