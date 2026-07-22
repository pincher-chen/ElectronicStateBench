#!/usr/bin/env python3
"""Create a fixed-size validation/test HCD split from successful manifests."""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path


def truthy(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "ok"}


def material_id(name: str) -> str:
    return name[:-7] if name.endswith(".tar.gz") else Path(name).stem


def tar_name(mid: str) -> str:
    return f"{mid}.tar.gz"


def ok_names_from_manifest(path: Path) -> set[str]:
    ok_names: set[str] = set()
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if truthy(row.get("ok", "")) or row.get("status", "") == "ok":
                mid = row.get("material_id", "")
                if mid:
                    ok_names.add(tar_name(mid))
    return ok_names


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list-file", required=True, help="Candidate tarball list")
    parser.add_argument("--manifest", action="append", required=True, help="Manifest to intersect; repeatable")
    parser.add_argument("--output-split", required=True)
    parser.add_argument("--output-list", required=True)
    parser.add_argument("--validation", type=int, default=2000)
    parser.add_argument("--test", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20270621)
    args = parser.parse_args()

    candidates = [line.strip() for line in Path(args.list_file).read_text().splitlines() if line.strip()]
    if len(candidates) != len(set(candidates)):
        raise ValueError(f"Duplicate names in {args.list_file}")

    ok_sets = [ok_names_from_manifest(Path(path)) for path in args.manifest]
    common_ok = set.intersection(*ok_sets)
    selected = [name for name in candidates if name in common_ok]
    selected_ids = {material_id(name) for name in selected}
    need_holdout = args.validation + args.test
    if len(selected) < need_holdout:
        raise ValueError(f"Need at least {need_holdout} successful samples, found {len(selected)}")

    shuffled = selected[:]
    random.Random(args.seed).shuffle(shuffled)
    validation = shuffled[: args.validation]
    test = shuffled[args.validation : need_holdout]
    train = shuffled[need_holdout:]
    split = {
        "seed": args.seed,
        "train": train,
        "validation": validation,
        "test": test,
    }

    out_split = Path(args.output_split)
    out_list = Path(args.output_list)
    out_split.parent.mkdir(parents=True, exist_ok=True)
    out_list.parent.mkdir(parents=True, exist_ok=True)
    out_split.write_text(json.dumps(split, indent=2, sort_keys=True) + "\n")
    out_list.write_text("\n".join(train + validation + test) + "\n")

    manifest_ok_counts = {str(path): len(ok_set) for path, ok_set in zip(args.manifest, ok_sets)}
    print(
        json.dumps(
            {
                "candidate_total": len(candidates),
                "common_ok": len(selected),
                "dropped": len(candidates) - len(selected),
                "dropped_examples": [name for name in candidates if material_id(name) not in selected_ids][:10],
                "manifest_ok_counts": manifest_ok_counts,
                "output_list": str(out_list),
                "output_split": str(out_split),
                "train": len(train),
                "validation": len(validation),
                "test": len(test),
                "seed": args.seed,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
