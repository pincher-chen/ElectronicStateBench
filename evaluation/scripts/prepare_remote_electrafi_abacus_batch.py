#!/usr/bin/env python3
"""Prepare remote ABACUS work directories for ElectraFI charge initialization."""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path


def patch_input(path: Path) -> None:
    text = path.read_text()
    replacements = {
        "suffix              Scf-Spinoff-H": "suffix              Scf-ElectraFI-Init",
        "init_chg            auto": "init_chg            file",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    if "init_chg            file" not in text:
        raise ValueError(f"Failed to set init_chg=file in {path}")
    if "read_file_dir" not in text:
        text += "\nread_file_dir       ./OUT.Scf-Spinoff\n"
    path.write_text(text)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--cube-root", type=Path, required=True)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--task-list", type=Path, default=None)
    parser.add_argument("--cube-mode", choices=["copy", "symlink"], default="copy")
    args = parser.parse_args()

    rows = list(csv.DictReader(args.manifest.open()))
    if args.limit > 0:
        rows = rows[: args.limit]

    args.work_root.mkdir(parents=True, exist_ok=True)
    task_paths: list[str] = []
    prepared_rows: list[dict[str, str]] = []

    for row in rows:
        mid = row["agm_id"]
        source = Path(row["remote_source_dir"])
        work = args.work_root / mid
        cube = args.cube_root / mid / "chg.cube"
        if not source.is_dir():
            raise FileNotFoundError(f"Missing source dir for {mid}: {source}")
        if not cube.is_file():
            raise FileNotFoundError(f"Missing cube for {mid}: {cube}")

        if work.exists():
            shutil.rmtree(work)
        (work / "OUT.Scf-Spinoff").mkdir(parents=True)
        for name in ["INPUT", "STRU", "KPT", "structure.mcif"]:
            src = source / name
            if src.exists():
                shutil.copy2(src, work / name)
        target_cube = work / "OUT.Scf-Spinoff" / "chg.cube"
        if args.cube_mode == "symlink":
            target_cube.symlink_to(cube.resolve())
        else:
            shutil.copy2(cube, target_cube)
        patch_input(work / "INPUT")

        task_paths.append(str(work))
        prepared_rows.append(
            {
                "agm_id": mid,
                "source_dir": str(source),
                "work_dir": str(work),
                "cube": str(cube),
            }
        )

    task_list = args.task_list or (args.work_root / "tasks.txt")
    task_list.write_text("\n".join(task_paths) + "\n")

    with (args.work_root / "prepared_manifest.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["agm_id", "source_dir", "work_dir", "cube"]
        )
        writer.writeheader()
        writer.writerows(prepared_rows)

    print(f"prepared={len(task_paths)} work_root={args.work_root} task_list={task_list}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
