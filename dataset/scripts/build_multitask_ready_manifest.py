#!/usr/bin/env python3
"""Validate and index the rhoHD-43K multitask-ready full dataset."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


REQUIRED_OPERATOR_FILES = (
    "rh.npz",
    "rs.npz",
    "rdm.npz",
    "lat.dat",
    "rlat.dat",
    "site_positions.dat",
    "frac_positions.dat",
    "element.dat",
    "orbital_types.dat",
    "info.json",
)


def material_id(value: str) -> str:
    name = Path(value).name
    if name.endswith(".tar.gz"):
        return name[:-7]
    if name.endswith(".CHGCAR.lz4"):
        return name[:-11]
    return Path(name).stem


def load_split(path: Path) -> tuple[dict[str, list[str]], list[str], dict[str, str]]:
    payload = json.loads(path.read_text())
    split_ids: dict[str, list[str]] = {}
    id_to_split: dict[str, str] = {}
    ordered: list[str] = []
    for key in ("train", "validation", "test"):
        ids = [material_id(item) for item in payload[key]]
        split_ids[key] = ids
        for mid in ids:
            if mid in id_to_split:
                raise ValueError(f"duplicate split ID: {mid}")
            id_to_split[mid] = key
            ordered.append(mid)
    return split_ids, ordered, id_to_split


def load_legacy_blacklist(path: Path | None) -> set[str]:
    if path is None or not path.exists():
        return set()
    result = set()
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            result.add(material_id(line))
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--split", required=True, type=Path)
    parser.add_argument("--legacy-electrafi-blacklist", type=Path)
    args = parser.parse_args()

    root = args.root.resolve()
    operators = root / "operators_npz"
    cubes = root / "charge3net_cubes"
    split_ids, ordered_ids, id_to_split = load_split(args.split)
    blacklist = load_legacy_blacklist(args.legacy_electrafi_blacklist)
    expected = set(ordered_ids)

    operator_ids = {p.name for p in operators.iterdir() if p.is_dir()}
    cube_ids = {p.stem for p in cubes.glob("*.cube")}
    errors: list[str] = []
    for label, observed in (("operators", operator_ids), ("cubes", cube_ids)):
        missing = sorted(expected - observed)
        extra = sorted(observed - expected)
        if missing:
            errors.append(f"{label}: missing {len(missing)} IDs; examples={missing[:10]}")
        if extra:
            errors.append(f"{label}: extra {len(extra)} IDs; examples={extra[:10]}")

    if any(p.is_symlink() for p in root.rglob("*")):
        errors.append("target tree contains symbolic links")
    h5_files = list(operators.rglob("*.h5"))
    if h5_files:
        errors.append(f"operators_npz unexpectedly contains {len(h5_files)} HDF5 files")

    rows = []
    missing_file_counts = {name: 0 for name in REQUIRED_OPERATOR_FILES}
    operator_bytes = 0
    cube_bytes = 0
    if not errors:
        for mid in ordered_ids:
            sample_dir = operators / mid
            file_sizes = {}
            for name in REQUIRED_OPERATOR_FILES:
                path = sample_dir / name
                if not path.is_file():
                    missing_file_counts[name] += 1
                    file_sizes[name] = 0
                else:
                    file_sizes[name] = path.stat().st_size
            cube = cubes / f"{mid}.cube"
            current_cube_bytes = cube.stat().st_size if cube.is_file() else 0
            current_operator_bytes = sum(file_sizes.values())
            operator_bytes += current_operator_bytes
            cube_bytes += current_cube_bytes
            rows.append(
                {
                    "material_id": mid,
                    "split": id_to_split[mid],
                    "operator_dir": str(sample_dir),
                    "charge_cube": str(cube),
                    "operator_bytes": current_operator_bytes,
                    "charge_cube_bytes": current_cube_bytes,
                    "has_h": int(file_sizes["rh.npz"] > 0),
                    "has_s": int(file_sizes["rs.npz"] > 0),
                    "has_dm": int(file_sizes["rdm.npz"] > 0),
                    "has_charge": int(current_cube_bytes > 0),
                    "legacy_electrafi_blacklist": int(mid in blacklist),
                }
            )
    missing_required = {key: value for key, value in missing_file_counts.items() if value}
    if missing_required:
        errors.append(f"missing required operator files: {missing_required}")
    if errors:
        raise SystemExit("\n".join(errors))

    fieldnames = list(rows[0])
    tmp_manifest = root / "manifest.csv.tmp"
    with tmp_manifest.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    tmp_manifest.replace(root / "manifest.csv")

    (root / "split.json").write_text(args.split.read_text())
    (root / "material_ids.txt").write_text("\n".join(ordered_ids) + "\n")
    (root / "charge3net_all_cubes.txt").write_text(
        "\n".join(str(cubes / f"{mid}.cube") for mid in ordered_ids) + "\n"
    )
    id_to_index = {mid: index for index, mid in enumerate(ordered_ids)}
    charge_split = {
        key: [id_to_index[mid] for mid in split_ids[key]]
        for key in ("train", "validation", "test")
    }
    (root / "charge3net_split.json").write_text(
        json.dumps(charge_split, indent=2, sort_keys=True) + "\n"
    )
    summary = {
        "schema": "rhoHD-43K-multitask-ready-v1",
        "samples": len(rows),
        "split_counts": {key: len(value) for key, value in split_ids.items()},
        "operator_bytes": operator_bytes,
        "charge_cube_bytes": cube_bytes,
        "total_bytes": operator_bytes + cube_bytes,
        "legacy_electrafi_blacklist_ids": len(blacklist & expected),
        "operator_required_files": list(REQUIRED_OPERATOR_FILES),
        "symbolic_links": 0,
        "hdf5_files": 0,
    }
    (root / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
