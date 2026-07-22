#!/usr/bin/env python3
"""Filter fixed graph train/val/test lists by successfully built D1 sidecars."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def mid(value: str) -> str:
    return Path(value.strip()).stem


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph-root", type=Path, required=True)
    parser.add_argument("--sidecar-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    valid = {path.stem for path in args.sidecar_root.glob("*.pt")}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"available_sidecars": len(valid), "splits": {}}
    for split in ("train", "val", "test"):
        source = [line.strip() for line in (args.graph_root / f"{split}.txt").read_text().splitlines() if line.strip()]
        kept = [name for name in source if mid(name) in valid]
        dropped = [name for name in source if mid(name) not in valid]
        (args.out_dir / f"{split}.txt").write_text("\n".join(kept) + ("\n" if kept else ""))
        (args.out_dir / f"dropped_{split}_missing_d1.txt").write_text("\n".join(dropped) + ("\n" if dropped else ""))
        summary["splits"][split] = {"source": len(source), "kept": len(kept), "dropped": len(dropped)}
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
