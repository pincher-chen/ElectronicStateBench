#!/usr/bin/env python3
"""Create a standalone material-to-one-step-DM-shard index."""

from __future__ import annotations

import argparse
import json
import tarfile
from pathlib import Path


MEMBER_SUFFIX = "/OUT.Scf-Spinoff-H-One/output_DM0.npz"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--worker-id", type=int, default=0)
    parser.add_argument("--merge-glob", default="", help="Merge matching partial JSON files instead of scanning tarballs.")
    args = parser.parse_args()

    if args.merge_glob:
        merged: dict[str, dict[str, str]] = {}
        for partial in sorted(args.out.parent.glob(args.merge_glob)):
            merged.update(json.loads(partial.read_text()))
        args.out.write_text(json.dumps(merged, indent=2, sort_keys=True) + "\n")
        summary = {"records": len(merged), "partials": len(list(args.out.parent.glob(args.merge_glob))), "out": str(args.out)}
        args.out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        print(json.dumps(summary, indent=2, sort_keys=True))
        return
    if not 0 <= args.worker_id < args.workers:
        raise ValueError("worker-id must be in [0, workers)")

    shard_dir = args.shard_root / "shards" if (args.shard_root / "shards").is_dir() else args.shard_root
    records: dict[str, dict[str, str]] = {}
    shards = sorted(shard_dir.glob("shard_*.tar.gz"))
    for shard_index, shard in enumerate(shards):
        if shard_index % args.workers != args.worker_id:
            continue
        with tarfile.open(shard, "r:gz") as archive:
            for member in archive.getnames():
                if member.endswith(MEMBER_SUFFIX):
                    material_id = member.split("/", 1)[0]
                    records[material_id] = {"shard": str(shard), "member": member}
        print(json.dumps({"shard": shard.name, "records": len(records)}), flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.workers == 1 else f".worker{args.worker_id:03d}-of-{args.workers:03d}"
    out = args.out.with_name(args.out.stem + suffix + args.out.suffix)
    out.write_text(json.dumps(records, indent=2, sort_keys=True) + "\n")
    summary = {"records": len(records), "shards": len(shards), "worker": args.worker_id, "workers": args.workers, "out": str(out)}
    out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
