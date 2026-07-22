#!/usr/bin/env python3
"""Integrate recovered samples and finalize one-step DM/charge manifests."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import tarfile
from pathlib import Path

from split_rhohd43k_one_step_dm_charge import CHARGE_SUFFIX, DM_SUFFIX, validate_restart


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_rows(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    partial = path.with_suffix(path.suffix + ".partial")
    with partial.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    partial.replace(path)


def recovered_rows(path: Path, suffix: str, charge: bool) -> list[dict[str, object]]:
    rows = []
    with tarfile.open(path, "r:gz") as tf:
        for info in tf:
            if not info.isfile():
                continue
            if not info.name.endswith(suffix):
                raise ValueError(f"unexpected recovered member: {info.name}")
            data = tf.extractfile(info).read()
            row: dict[str, object] = {
                "source_shard": path.name,
                "material_id": info.name.split("/", 1)[0],
                "member": info.name,
                "payload_bytes": len(data),
                "payload_sha256": hashlib.sha256(data).hexdigest(),
            }
            if charge:
                row.update(validate_restart(data))
            rows.append(row)
    return rows


def write_lines(path: Path, values: list[str]) -> None:
    partial = path.with_suffix(path.suffix + ".partial")
    partial.write_text("".join(f"{value}\n" for value in values))
    partial.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--dm-root", type=Path, required=True)
    parser.add_argument("--charge-root", type=Path, required=True)
    parser.add_argument(
        "--recovered-ids", nargs="+", default=["agm002133203", "agm026709545"]
    )
    args = parser.parse_args()

    recovered_name = "shard_recovered_20260721.tar.gz"
    dm_manifest = args.dm_root / "member_manifest.csv"
    charge_manifest = args.charge_root / "member_manifest.csv"
    dm_rows: list[dict[str, object]] = [
        row for row in read_rows(dm_manifest) if row["source_shard"] != recovered_name
    ]
    charge_rows: list[dict[str, object]] = [
        row for row in read_rows(charge_manifest) if row["source_shard"] != recovered_name
    ]
    dm_rows.extend(recovered_rows(args.dm_root / "shards" / recovered_name, DM_SUFFIX, False))
    charge_rows.extend(
        recovered_rows(args.charge_root / "shards" / recovered_name, CHARGE_SUFFIX, True)
    )
    dm_rows.sort(key=lambda row: (str(row["source_shard"]), str(row["material_id"])))
    charge_rows.sort(key=lambda row: (str(row["source_shard"]), str(row["material_id"])))
    dm_ids = {str(row["material_id"]) for row in dm_rows}
    charge_ids = {str(row["material_id"]) for row in charge_rows}
    if dm_ids != charge_ids or len(dm_rows) != len(dm_ids) or len(charge_rows) != len(charge_ids):
        raise ValueError("DM/charge IDs are unequal or duplicated after recovery integration")

    dm_fields = ["source_shard", "material_id", "member", "payload_bytes", "payload_sha256"]
    charge_fields = dm_fields + [
        "gamma_only",
        "npwtot",
        "nspin",
        "reciprocal_dtype",
        "rhog_dtype",
        "file_bytes",
    ]
    write_rows(dm_manifest, dm_rows, dm_fields)
    write_rows(charge_manifest, charge_rows, charge_fields)

    requested = [line.strip() for line in (args.source_root / "sample_ids.txt").read_text().splitlines() if line.strip()]
    missing_before = [
        line.strip()
        for line in (args.source_root / "missing_samples.txt").read_text().splitlines()
        if line.strip()
    ]
    recovered = set(args.recovered_ids)
    if not recovered <= dm_ids:
        raise ValueError(f"recovered IDs absent from finalized data: {sorted(recovered-dm_ids)}")
    missing_after = sorted(set(missing_before) - recovered)
    for root in (args.dm_root, args.charge_root):
        write_lines(root / "available_sample_ids.txt", sorted(dm_ids))
        write_lines(root / "requested_sample_ids.txt", requested)
        write_lines(root / "source_missing_samples_before_recovery.txt", sorted(set(missing_before)))
        write_lines(root / "missing_samples.txt", missing_after)
        summary_path = root / "split_summary.json"
        summary = json.loads(summary_path.read_text())
        summary.update(
            canonical_samples=len(dm_ids),
            recovered_samples=sorted(recovered),
            missing_samples_after_recovery=len(missing_after),
            canonical_shards=len(list((root / "shards").glob("shard_*.tar.gz"))),
        )
        partial = summary_path.with_suffix(summary_path.suffix + ".partial")
        partial.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        partial.replace(summary_path)
    print(
        json.dumps(
            {
                "canonical_samples": len(dm_ids),
                "recovered_samples": sorted(recovered),
                "missing_samples_after_recovery": len(missing_after),
                "dm_rows": len(dm_rows),
                "charge_rows": len(charge_rows),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
