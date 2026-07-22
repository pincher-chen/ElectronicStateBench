#!/usr/bin/env python3
"""Build a material-id index for one-step matrix shard tarballs."""

from __future__ import annotations

import argparse
import json
import tarfile
from pathlib import Path


ONE_STEP_SUBDIR = "OUT.Scf-Spinoff-H-One"


def material_id(value: str) -> str:
    path = Path(value)
    if path.suffix == ".pt":
        return path.stem
    return value.strip().rstrip("/").split("/")[-1]


def records_from_lists(root: Path, matrix_file: str) -> dict[str, dict[str, str]]:
    list_dir = root / "lists"
    shard_dir = root / "shards"
    records: dict[str, dict[str, str]] = {}
    if not list_dir.is_dir():
        return records
    for list_path in sorted(list_dir.glob("shard_*.ids")):
        shard_path = shard_dir / f"{list_path.stem}.tar.gz"
        if not shard_path.is_file():
            raise FileNotFoundError(f"Missing shard for {list_path}: {shard_path}")
        for line in list_path.read_text().splitlines():
            mid = material_id(line)
            if not mid:
                continue
            records[mid] = {
                "shard": str(shard_path),
                "member": f"{mid}/{ONE_STEP_SUBDIR}/{matrix_file}",
            }
    return records


def records_from_tar_listing(root: Path, matrix_file: str) -> dict[str, dict[str, str]]:
    shard_dir = root / "shards" if (root / "shards").is_dir() else root
    suffix = f"/{ONE_STEP_SUBDIR}/{matrix_file}"
    records: dict[str, dict[str, str]] = {}
    for shard_path in sorted(shard_dir.glob("shard_*.tar.gz")):
        with tarfile.open(shard_path, "r:gz") as tf:
            for member in tf.getnames():
                if not member.endswith(suffix):
                    continue
                mid = member.split("/", 1)[0]
                records[mid] = {"shard": str(shard_path), "member": member}
    return records


def validate_members(records: dict[str, dict[str, str]]) -> int:
    missing = 0
    by_shard: dict[str, set[str]] = {}
    for rec in records.values():
        by_shard.setdefault(rec["shard"], set()).add(rec["member"])
    for shard, wanted in by_shard.items():
        with tarfile.open(shard, "r:gz") as tf:
            existing = set(tf.getnames())
        missing += len(wanted - existing)
    return missing


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--one-step-root", required=True)
    parser.add_argument("--matrix-file", default="output_HR0.npz")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--scan-tar", action="store_true", help="Ignore lists/ and build the index from tar listings.")
    parser.add_argument("--validate", action="store_true", help="Verify indexed members exist in tarballs.")
    args = parser.parse_args()

    root = Path(args.one_step_root).resolve()
    records = records_from_tar_listing(root, args.matrix_file) if args.scan_tar else records_from_lists(root, args.matrix_file)
    if not records:
        records = records_from_tar_listing(root, args.matrix_file)

    missing_members = validate_members(records) if args.validate else None
    out_path = args.out or (root / f"{Path(args.matrix_file).stem}_index.json")
    out_path.write_text(json.dumps(records, indent=2, sort_keys=True) + "\n")
    summary = {
        "one_step_root": str(root),
        "matrix_file": args.matrix_file,
        "records": len(records),
        "out": str(out_path),
        "missing_members": missing_members,
    }
    (out_path.with_suffix(".summary.json")).write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
