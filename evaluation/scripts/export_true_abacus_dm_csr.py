#!/usr/bin/env python3
"""Export ABACUS true output_DM0.npz files as init_chg=dm CSR files."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from export_true_abacus_h_csr import load_blocks, load_ids, write_abacus_csr


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", required=True, help="Directory containing <id>/output_DM0.npz")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--ids-file")
    parser.add_argument("--ids", default="")
    parser.add_argument("--threshold", type=float, default=1e-12)
    args = parser.parse_args()

    ids = load_ids(Path(args.ids_file) if args.ids_file else None, args.ids)
    if not ids:
        raise SystemExit("No ids provided")

    source_root = Path(args.source_root)
    out_dir = Path(args.out_dir)
    rows = []
    for material_id in ids:
        npz_path = source_root / material_id / "output_DM0.npz"
        if not npz_path.exists():
            raise FileNotFoundError(npz_path)
        lattice, atom_info, blocks_by_r, norb = load_blocks(npz_path)
        csr_path = out_dir / material_id / "dmrs1_nao.csr"
        nnz = write_abacus_csr(csr_path, lattice, atom_info, blocks_by_r, norb, args.threshold)
        rows.append(
            {
                "material_id": material_id,
                "csr_path": str(csr_path),
                "norb": norb,
                "n_r_blocks": len(blocks_by_r),
                "nnz": nnz,
                "threshold": args.threshold,
            }
        )
        print(f"[export_true_abacus_dm_csr] {material_id} norb={norb} R={len(blocks_by_r)} nnz={nnz}", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["material_id", "csr_path", "norb", "n_r_blocks", "nnz", "threshold"])
        writer.writeheader()
        writer.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
