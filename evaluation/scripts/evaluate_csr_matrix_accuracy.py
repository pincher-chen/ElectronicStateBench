#!/usr/bin/env python3
"""Evaluate ABACUS matrix CSR files against reference CSR files."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix


R_RE = re.compile(r"^\s*(-?\d+)\s+(-?\d+)\s+(-?\d+)\s+(\d+)\s*$")


def load_ids(path: Path) -> list[str]:
    seen: set[str] = set()
    ids: list[str] = []
    for line in path.read_text().splitlines():
        item = line.strip()
        if item and item not in seen:
            seen.add(item)
            ids.append(item)
    return ids


def parse_csr(path: Path) -> tuple[int, dict[tuple[int, int, int], csr_matrix]]:
    lines = path.read_text(errors="ignore").splitlines()
    norb = None
    for line in lines[:80]:
        if "number of localized basis" in line:
            norb = int(line.split()[0])
            break
    if norb is None:
        raise ValueError(f"cannot find norb in {path}")

    matrices: dict[tuple[int, int, int], csr_matrix] = {}
    i = 0
    while i < len(lines):
        match = R_RE.match(lines[i])
        if not match:
            i += 1
            continue
        r_key = tuple(int(value) for value in match.group(1, 2, 3))
        nnz = int(match.group(4))
        j = i + 1
        while j < len(lines) and not lines[j].strip():
            j += 1
        if j >= len(lines) or not lines[j].lstrip().startswith("# CSR values"):
            i += 1
            continue

        j += 1
        values: list[float] = []
        while j < len(lines) and not lines[j].lstrip().startswith("# CSR column indices"):
            if lines[j].strip():
                values.extend(float(value) for value in lines[j].split())
            j += 1
            if len(values) >= nnz:
                break
        while j < len(lines) and not lines[j].lstrip().startswith("# CSR column indices"):
            j += 1

        j += 1
        indices: list[int] = []
        while j < len(lines) and not lines[j].lstrip().startswith("# CSR row pointers"):
            if lines[j].strip():
                indices.extend(int(value) for value in lines[j].split())
            j += 1
            if len(indices) >= nnz:
                break
        while j < len(lines) and not lines[j].lstrip().startswith("# CSR row pointers"):
            j += 1

        j += 1
        indptr: list[int] = []
        while j < len(lines) and len(indptr) < norb + 1:
            text = lines[j].strip()
            if not text:
                j += 1
                continue
            indptr.extend(int(value) for value in text.split())
            j += 1
        if len(values) != nnz or len(indices) != nnz or len(indptr) != norb + 1:
            raise ValueError(
                f"{path}: malformed block {r_key}: "
                f"values={len(values)}/{nnz} indices={len(indices)}/{nnz} "
                f"indptr={len(indptr)}/{norb + 1}"
            )

        matrices[r_key] = csr_matrix(
            (np.asarray(values), np.asarray(indices), np.asarray(indptr)),
            shape=(norb, norb),
        )
        i = j
    return norb, matrices


def sample_metrics(
    pred: dict[tuple[int, int, int], csr_matrix],
    ref: dict[tuple[int, int, int], csr_matrix],
    norb: int,
) -> dict[str, float | int]:
    shape = (norb, norb)
    zero = csr_matrix(shape)
    dense_abs_sum = 0.0
    dense_count = 0
    ref_support_abs_sum = 0.0
    ref_support_count = 0
    union_support_abs_sum = 0.0
    union_support_count = 0

    for key in sorted(set(pred) | set(ref)):
        pred_mat = pred.get(key, zero)
        ref_mat = ref.get(key, zero)
        diff = (pred_mat - ref_mat).tocsr()
        dense_abs_sum += float(np.abs(diff.data).sum())
        dense_count += norb * norb

        if ref_mat.nnz:
            ref_rows, ref_cols = ref_mat.nonzero()
            ref_diff = pred_mat[ref_rows, ref_cols].A.ravel() - ref_mat.data
            ref_support_abs_sum += float(np.abs(ref_diff).sum())
            ref_support_count += int(ref_mat.nnz)

        union_mask = (pred_mat != 0) + (ref_mat != 0)
        if union_mask.nnz:
            rows, cols = union_mask.nonzero()
            union_diff = pred_mat[rows, cols].A.ravel() - ref_mat[rows, cols].A.ravel()
            union_support_abs_sum += float(np.abs(union_diff).sum())
            union_support_count += int(union_mask.nnz)

    return {
        "dense_abs_sum": dense_abs_sum,
        "dense_count": dense_count,
        "dense_mae": dense_abs_sum / dense_count if dense_count else float("nan"),
        "ref_support_abs_sum": ref_support_abs_sum,
        "ref_support_count": ref_support_count,
        "ref_support_mae": ref_support_abs_sum / ref_support_count if ref_support_count else float("nan"),
        "union_support_abs_sum": union_support_abs_sum,
        "union_support_count": union_support_count,
        "union_support_mae": union_support_abs_sum / union_support_count if union_support_count else float("nan"),
        "n_r_blocks_union": len(set(pred) | set(ref)),
        "n_r_blocks_pred": len(pred),
        "n_r_blocks_ref": len(ref),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids-file", required=True)
    parser.add_argument("--pred-root", required=True)
    parser.add_argument("--ref-root", required=True)
    parser.add_argument("--csr-name", default="hrs1_nao.csr")
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    pred_root = Path(args.pred_root)
    ref_root = Path(args.ref_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    totals = {
        "dense_abs_sum": 0.0,
        "dense_count": 0,
        "ref_support_abs_sum": 0.0,
        "ref_support_count": 0,
        "union_support_abs_sum": 0.0,
        "union_support_count": 0,
    }
    for material_id in load_ids(Path(args.ids_file)):
        pred_path = pred_root / material_id / args.csr_name
        ref_path = ref_root / material_id / args.csr_name
        if not pred_path.exists():
            raise FileNotFoundError(pred_path)
        if not ref_path.exists():
            raise FileNotFoundError(ref_path)
        pred_norb, pred = parse_csr(pred_path)
        ref_norb, ref = parse_csr(ref_path)
        if pred_norb != ref_norb:
            raise ValueError(f"{material_id}: pred_norb={pred_norb} ref_norb={ref_norb}")
        metrics = sample_metrics(pred, ref, pred_norb)
        for key in totals:
            totals[key] += metrics[key]  # type: ignore[operator]
        row = {"material_id": material_id, "norb": pred_norb, **metrics}
        rows.append(row)
        print(
            f"[evaluate_csr_matrix_accuracy] {material_id} "
            f"dense_mae={metrics['dense_mae']:.12g} "
            f"ref_support_mae={metrics['ref_support_mae']:.12g} "
            f"union_support_mae={metrics['union_support_mae']:.12g}",
            flush=True,
        )

    summary = {
        "samples": len(rows),
        "ids_file": args.ids_file,
        "pred_root": args.pred_root,
        "ref_root": args.ref_root,
        "csr_name": args.csr_name,
        **totals,
        "dense_mae": totals["dense_abs_sum"] / totals["dense_count"] if totals["dense_count"] else float("nan"),
        "ref_support_mae": (
            totals["ref_support_abs_sum"] / totals["ref_support_count"]
            if totals["ref_support_count"]
            else float("nan")
        ),
        "union_support_mae": (
            totals["union_support_abs_sum"] / totals["union_support_count"]
            if totals["union_support_count"]
            else float("nan")
        ),
        "macro_dense_mae": float(np.mean([row["dense_mae"] for row in rows])) if rows else float("nan"),
        "macro_ref_support_mae": float(np.mean([row["ref_support_mae"] for row in rows])) if rows else float("nan"),
        "macro_union_support_mae": float(np.mean([row["union_support_mae"] for row in rows])) if rows else float("nan"),
    }

    with (out_dir / "per_sample.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()) if rows else ["material_id"])
        writer.writeheader()
        writer.writerows(rows)
    (out_dir / "metrics_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
