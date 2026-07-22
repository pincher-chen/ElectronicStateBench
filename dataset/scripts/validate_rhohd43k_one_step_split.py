#!/usr/bin/env python3
"""Re-read every split DM/charge member and verify its source SHA-256."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import tarfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from split_rhohd43k_one_step_dm_charge import validate_restart


def load_expected(root: Path) -> dict[str, dict[str, dict[str, str]]]:
    by_shard: dict[str, dict[str, dict[str, str]]] = {}
    with (root / "member_manifest.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            by_shard.setdefault(row["source_shard"], {})[row["member"]] = row
    return by_shard


def validate_shard(job: tuple[str, dict[str, dict[str, str]], bool]) -> dict[str, Any]:
    path_s, expected, charge = job
    path = Path(path_s)
    seen: set[str] = set()
    payload_bytes = 0
    with tarfile.open(path, "r:gz") as tf:
        for info in tf:
            if not info.isfile():
                continue
            if info.name not in expected:
                raise ValueError(f"unexpected member in {path}: {info.name}")
            data = tf.extractfile(info).read()
            row = expected[info.name]
            if len(data) != int(row["payload_bytes"]):
                raise ValueError(f"size mismatch in {path}: {info.name}")
            if hashlib.sha256(data).hexdigest() != row["payload_sha256"]:
                raise ValueError(f"SHA-256 mismatch in {path}: {info.name}")
            if charge:
                precision = validate_restart(data)
                if precision["reciprocal_dtype"] != "<f8" or precision["rhog_dtype"] != "<c16":
                    raise ValueError(f"precision mismatch in {path}: {info.name}")
            payload_bytes += len(data)
            seen.add(info.name)
    missing = set(expected) - seen
    if missing:
        raise ValueError(f"missing {len(missing)} members in {path}: {sorted(missing)[:3]}")
    return {
        "shard": path.name,
        "members": len(seen),
        "payload_bytes": payload_bytes,
        "archive_bytes": path.stat().st_size,
        "charge_restart_validated": charge,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dm-root", type=Path, required=True)
    parser.add_argument("--charge-root", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    jobs = []
    for root, charge in ((args.dm_root, False), (args.charge_root, True)):
        expected = load_expected(root)
        archives = {path.name: path for path in (root / "shards").glob("shard_*.tar.gz")}
        if set(expected) != set(archives):
            raise ValueError(
                f"manifest/archive mismatch for {root}: "
                f"manifest_only={sorted(set(expected)-set(archives))[:3]}, "
                f"archive_only={sorted(set(archives)-set(expected))[:3]}"
            )
        jobs.extend((str(archives[name]), rows, charge) for name, rows in expected.items())

    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(validate_shard, job): job[0] for job in jobs}
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(json.dumps(result, sort_keys=True), flush=True)
    summary = {
        "schema": "rhoHD-43K.one-step-split-validation.v1",
        "status": "ok",
        "archives": len(results),
        "dm_archives": sum(not row["charge_restart_validated"] for row in results),
        "charge_archives": sum(bool(row["charge_restart_validated"]) for row in results),
        "members": sum(row["members"] for row in results),
        "payload_bytes": sum(row["payload_bytes"] for row in results),
        "archive_bytes": sum(row["archive_bytes"] for row in results),
        "checks": [
            "gzip/tar stream integrity",
            "member name and count",
            "payload byte count",
            "payload SHA-256 against combined source",
            "charge restart float64/complex128 record validation",
        ],
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output_json.with_suffix(args.output_json.suffix + ".partial")
    partial.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    partial.replace(args.output_json)
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
