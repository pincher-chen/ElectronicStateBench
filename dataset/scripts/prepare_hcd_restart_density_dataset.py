#!/usr/bin/env python3
"""Build Charge3Net/ElectraFI density targets from ABACUS native charge restarts.

The native ABACUS file stores rho(G), not rho(r).  We use the matching HCD cube
only for structure and FFT grid metadata, then reconstruct a high-precision
real-space density from the restart coefficients.
"""

from __future__ import annotations

import argparse
import csv
import json
import struct
import tarfile
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import lz4.frame
import numpy as np
from ase.data import chemical_symbols
from ase.io.cube import read_cube_data
from ase.units import Bohr


RESTART_SUFFIX = "OUT.Scf-Spinoff-H/Scf-Spinoff-H-CHARGE-DENSITY.restart"
CUBE_SUFFIXES = ("OUT.Scf-Spinoff-H/chg.cube", "OUT.Scf-Spinoff/SPIN1_CHG.cube")


def material_id(name: str) -> str:
    return name[:-7] if name.endswith(".tar.gz") else Path(name).stem


def load_split(path: Path, limit_per_split: int = 0) -> dict[str, list[str]]:
    split = json.loads(path.read_text())
    out: dict[str, list[str]] = {}
    for key in ("train", "validation", "test"):
        values = list(split[key])
        if limit_per_split > 0:
            values = values[:limit_per_split]
        out[key] = values
    return out


def find_member(names: set[str], mid: str, suffixes: tuple[str, ...] | list[str]) -> str:
    for suffix in suffixes:
        preferred = f"{mid}/{suffix}"
        if preferred in names:
            return preferred
        matches = [name for name in names if name.endswith("/" + suffix) or name == suffix]
        if matches:
            return matches[0]
    raise FileNotFoundError(f"Cannot find any of {suffixes} for {mid}")


def read_tar_member(tar_path: Path, mid: str, suffixes: tuple[str, ...] | list[str]) -> tuple[str, bytes]:
    with tarfile.open(tar_path, "r:gz") as tf:
        names = set(tf.getnames())
        member = find_member(names, mid, suffixes)
        fh = tf.extractfile(member)
        if fh is None:
            raise FileNotFoundError(member)
        return member, fh.read()


def parse_cube_metadata(cube_bytes: bytes) -> tuple[list[str], np.ndarray, Any, dict[str, Any]]:
    text = cube_bytes.decode("utf-8", errors="replace")
    lines = text.splitlines()
    natoms = abs(int(lines[2].split()[0]))
    header_lines = lines[: 6 + natoms]
    with tempfile.NamedTemporaryFile(suffix=".cube") as tmp:
        tmp.write(cube_bytes)
        tmp.flush()
        cube_density_raw, atoms = read_cube_data(tmp.name)
    atom_rows = []
    for line in lines[6 : 6 + natoms]:
        parts = line.split()
        z = int(parts[0])
        atom_rows.append({"symbol": chemical_symbols[z], "charge": float(parts[1])})
    meta = {
        "natoms": len(atoms),
        "shape": list(np.asarray(cube_density_raw).shape),
        "volume": float(atoms.get_volume()),
        "header_charge": float(sum(row["charge"] for row in atom_rows)),
        "atom_rows": atom_rows,
    }
    return header_lines, np.asarray(cube_density_raw, dtype=np.float64), atoms, meta


class RestartReader:
    def __init__(self, data: bytes):
        self.data = data
        self.offset = 0

    def read_int(self) -> int:
        value = struct.unpack_from("<i", self.data, self.offset)[0]
        self.offset += 4
        return int(value)

    def read_doubles(self, count: int) -> np.ndarray:
        arr = np.frombuffer(self.data, dtype="<f8", count=count, offset=self.offset).copy()
        self.offset += 8 * count
        return arr

    def read_ints(self, count: int) -> np.ndarray:
        arr = np.frombuffer(self.data, dtype="<i4", count=count, offset=self.offset).copy()
        self.offset += 4 * count
        return arr

    def read_complex(self, count: int) -> np.ndarray:
        arr = np.frombuffer(self.data, dtype="<c16", count=count, offset=self.offset).copy()
        self.offset += 16 * count
        return arr


def parse_restart_rhog(restart_bytes: bytes) -> dict[str, Any]:
    reader = RestartReader(restart_bytes)
    marker = reader.read_int()
    if marker != 3:
        raise ValueError(f"Unexpected restart header marker {marker}, expected 3")
    gamma_only = reader.read_int()
    npwtot = reader.read_int()
    nspin = reader.read_int()
    end_marker = reader.read_int()
    if end_marker != marker:
        raise ValueError("Mismatched restart header marker")

    marker = reader.read_int()
    if marker != 9:
        raise ValueError(f"Unexpected reciprocal-lattice marker {marker}, expected 9")
    reciprocal_lattice = reader.read_doubles(9).reshape(3, 3)
    end_marker = reader.read_int()
    if end_marker != marker:
        raise ValueError("Mismatched reciprocal-lattice marker")

    marker = reader.read_int()
    if marker != 3 * npwtot:
        raise ValueError(f"Unexpected Miller marker {marker}, expected {3 * npwtot}")
    miller = reader.read_ints(3 * npwtot).reshape(npwtot, 3)
    end_marker = reader.read_int()
    if end_marker != marker:
        raise ValueError("Mismatched Miller marker")

    rhog = []
    for _ in range(nspin):
        marker = reader.read_int()
        if marker != npwtot:
            raise ValueError(f"Unexpected rho(G) marker {marker}, expected {npwtot}")
        rhog.append(reader.read_complex(npwtot))
        end_marker = reader.read_int()
        if end_marker != marker:
            raise ValueError("Mismatched rho(G) marker")
    return {
        "gamma_only": gamma_only,
        "npwtot": npwtot,
        "nspin": nspin,
        "reciprocal_lattice": reciprocal_lattice,
        "miller": miller,
        "rhog": rhog,
    }


def rhog_to_cube_density_raw(parsed: dict[str, Any], shape: tuple[int, int, int]) -> np.ndarray:
    if int(parsed["nspin"]) < 1:
        raise ValueError("restart has no spin channel")
    grid = np.zeros(shape, dtype=np.complex128)
    miller = np.asarray(parsed["miller"], dtype=np.int64)
    values = np.asarray(parsed["rhog"][0], dtype=np.complex128)
    grid[miller[:, 0] % shape[0], miller[:, 1] % shape[1], miller[:, 2] % shape[2]] = values
    return np.fft.ifftn(grid).real * int(np.prod(shape))


def write_cube(path: Path, header_lines: list[str], density_raw: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".partial")
    with tmp_path.open("w") as handle:
        for line in header_lines:
            handle.write(line.rstrip() + "\n")
        flat = np.asarray(density_raw, dtype=np.float64).ravel(order="C")
        for start in range(0, flat.size, 6):
            handle.write("".join(f" {value:22.14E}" for value in flat[start : start + 6]) + "\n")
    tmp_path.replace(path)


def write_minimal_chgcar(path: Path, atoms: Any, density_e_per_a3: np.ndarray) -> None:
    symbols = atoms.get_chemical_symbols()
    unique_symbols = []
    for symbol in symbols:
        if symbol not in unique_symbols:
            unique_symbols.append(symbol)
    counts = [symbols.count(symbol) for symbol in unique_symbols]
    with path.open("w") as handle:
        handle.write("HCD ABACUS restart rho(G) converted for ELECTRAFI\n")
        handle.write("1.0\n")
        for vec in np.asarray(atoms.cell.array, dtype=float):
            handle.write(f"  {vec[0]:20.12f} {vec[1]:20.12f} {vec[2]:20.12f}\n")
        handle.write("  " + "  ".join(unique_symbols) + "\n")
        handle.write("  " + "  ".join(str(x) for x in counts) + "\n")
        handle.write("Direct\n")
        scaled = atoms.get_scaled_positions(wrap=True)
        for symbol in unique_symbols:
            for i, current in enumerate(symbols):
                if current == symbol:
                    pos = scaled[i]
                    handle.write(f"  {pos[0]:20.12f} {pos[1]:20.12f} {pos[2]:20.12f}\n")
        handle.write("\n")
        nx, ny, nz = density_e_per_a3.shape
        handle.write(f"  {nx:d}  {ny:d}  {nz:d}\n")
        flat = (density_e_per_a3 * atoms.get_volume()).ravel(order="F")
        for start in range(0, flat.size, 5):
            handle.write("".join(f" {value:22.14E}" for value in flat[start : start + 5]) + "\n")


def convert_one(job: tuple[str, str, str, str, bool]) -> dict[str, Any]:
    sample_name, hcd_dir_text, restart_dir_text, out_dir_text, overwrite = job
    mid = material_id(sample_name)
    hcd_tar = Path(hcd_dir_text) / f"{mid}.tar.gz"
    restart_tar = Path(restart_dir_text) / f"{mid}.tar.gz"
    out_dir = Path(out_dir_text)
    cube_out = out_dir / "charge3net_cubes" / f"{mid}.cube"
    chgcar_out = out_dir / "electrafi" / "chgcar_lz4" / f"{mid}.CHGCAR.lz4"
    row: dict[str, Any] = {
        "material_id": mid,
        "hcd_tar": str(hcd_tar),
        "restart_tar": str(restart_tar),
        "cube": str(cube_out),
        "chgcar_lz4": str(chgcar_out),
        "status": "error",
    }
    try:
        if cube_out.exists() and chgcar_out.exists() and not overwrite:
            row["status"] = "exists"
            return row
        cube_member, cube_bytes = read_tar_member(hcd_tar, mid, CUBE_SUFFIXES)
        restart_member, restart_bytes = read_tar_member(restart_tar, mid, [RESTART_SUFFIX])
        header_lines, cube_ref_raw, atoms, cube_meta = parse_cube_metadata(cube_bytes)
        parsed = parse_restart_rhog(restart_bytes)
        density_raw = rhog_to_cube_density_raw(parsed, tuple(cube_ref_raw.shape))

        write_cube(cube_out, header_lines, density_raw)
        density_e_per_a3 = density_raw / (Bohr**3)
        chgcar_out.parent.mkdir(parents=True, exist_ok=True)
        tmp_chgcar = chgcar_out.with_suffix("")
        write_minimal_chgcar(tmp_chgcar, atoms, density_e_per_a3)
        with tmp_chgcar.open("rb") as src, lz4.frame.open(chgcar_out, "wb") as dst:
            dst.write(src.read())
        tmp_chgcar.unlink()

        dv_bohr3 = (atoms.get_volume() / (Bohr**3)) / int(np.prod(density_raw.shape))
        restart_electrons = float(density_raw.sum() * dv_bohr3)
        cube_electrons = float(cube_ref_raw.sum() * dv_bohr3)
        rel_to_cube = float(np.linalg.norm(density_raw - cube_ref_raw) / np.linalg.norm(cube_ref_raw))

        counts: dict[str, int] = {}
        charges: dict[str, set[float]] = {}
        for atom in cube_meta["atom_rows"]:
            symbol = atom["symbol"]
            counts[symbol] = counts.get(symbol, 0) + 1
            charges.setdefault(symbol, set()).add(float(atom["charge"]))
        row.update(
            {
                "status": "ok",
                "cube_member": cube_member,
                "restart_member": restart_member,
                "gamma_only": parsed["gamma_only"],
                "npwtot": parsed["npwtot"],
                "nspin": parsed["nspin"],
                "natoms": cube_meta["natoms"],
                "nx": density_raw.shape[0],
                "ny": density_raw.shape[1],
                "nz": density_raw.shape[2],
                "volume": cube_meta["volume"],
                "header_charge": cube_meta["header_charge"],
                "cube_electrons": cube_electrons,
                "restart_electrons": restart_electrons,
                "restart_vs_cube_rel_l2": rel_to_cube,
                "restart_vs_cube_mae_raw": float(np.mean(np.abs(density_raw - cube_ref_raw))),
                "density_min_raw": float(density_raw.min()),
                "density_max_raw": float(density_raw.max()),
                "symbol_counts": json.dumps(counts, sort_keys=True),
                "element_charges": json.dumps({k: sorted(v) for k, v in charges.items()}, sort_keys=True),
                "error": "",
            }
        )
    except Exception as exc:  # noqa: BLE001
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row


def write_outputs(out_dir: Path, split: dict[str, list[str]], rows: list[dict[str, Any]]) -> dict[str, Any]:
    ok_by_id = {row["material_id"]: row for row in rows if row["status"] in {"ok", "exists"}}
    ordered_ids: list[str] = []
    for key in ("train", "validation", "test"):
        for sample_name in split[key]:
            mid = material_id(sample_name)
            if mid in ok_by_id:
                ordered_ids.append(mid)

    all_cubes = out_dir / "charge3net_all_cubes.txt"
    all_cubes.write_text(
        "\n".join(str(Path(ok_by_id[mid]["cube"]).resolve()) for mid in ordered_ids) + "\n"
    )
    (out_dir / "charge3net_cubes" / "filelist.txt").write_text(
        "\n".join(Path(ok_by_id[mid]["cube"]).name for mid in ordered_ids) + "\n"
    )
    id_to_index = {mid: idx for idx, mid in enumerate(ordered_ids)}
    charge_split = {}
    for key in ("train", "validation", "test"):
        charge_split[key] = [
            id_to_index[material_id(sample_name)]
            for sample_name in split[key]
            if material_id(sample_name) in id_to_index
        ]
    (out_dir / "charge3net_split.json").write_text(json.dumps(charge_split, indent=2, sort_keys=True) + "\n")

    electrafi_dir = out_dir / "electrafi"
    electrafi_dir.mkdir(parents=True, exist_ok=True)
    for key in ("train", "validation", "test"):
        list_name = "val.txt" if key == "validation" else f"{key}.txt"
        paths = [
            str(Path(ok_by_id[material_id(sample_name)]["chgcar_lz4"]).resolve())
            for sample_name in split[key]
            if material_id(sample_name) in ok_by_id
        ]
        (electrafi_dir / list_name).write_text("\n".join(paths) + "\n")

    by_element: dict[str, set[float]] = {}
    for row in ok_by_id.values():
        for symbol, values in json.loads(row.get("element_charges", "{}")).items():
            by_element.setdefault(symbol, set()).update(float(v) for v in values)
    overrides = {
        key: int(next(iter(values)))
        for key, values in sorted(by_element.items())
        if len(values) == 1 and float(next(iter(values))).is_integer()
    }
    (electrafi_dir / "valence_overrides.txt").write_text(
        ",".join(f"{key}={value}" for key, value in overrides.items()) + "\n"
    )
    summary = {
        "ok": len(ok_by_id),
        "charge3net_all_cubes": str(all_cubes),
        "charge3net_split": str(out_dir / "charge3net_split.json"),
        "electrafi_dir": str(electrafi_dir),
        "split_counts": {key: len(value) for key, value in charge_split.items()},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hcd-dir", default="/path/to/rhoHD-43K/raw/abacus_original/converged_h_s")
    parser.add_argument("--restart-dir", default="/path/to/rhoHD-43K/raw/abacus_original/converged_charge_restart")
    parser.add_argument("--split", default="/path/to/rhoHD-43K/processed/legacy_hcd_processed/lists/full/split.json")
    parser.add_argument("--output-dir", default="data/processed/hcd_restart_density")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit-per-split", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--allow-errors", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    split = load_split(Path(args.split), args.limit_per_split)
    samples = split["train"] + split["validation"] + split["test"]
    jobs = [
        (sample, args.hcd_dir, args.restart_dir, str(out_dir), bool(args.overwrite))
        for sample in samples
    ]

    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as executor:
        futures = [executor.submit(convert_one, job) for job in jobs]
        for future in as_completed(futures):
            rows.append(future.result())
            if len(rows) % 10 == 0:
                print(f"processed {len(rows)}/{len(jobs)}", flush=True)
    rows.sort(key=lambda row: row["material_id"])

    fieldnames = sorted({key for row in rows for key in row})
    with (out_dir / "manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    summary = write_outputs(out_dir, split, rows)
    errors = sum(row["status"] == "error" for row in rows)
    summary["errors"] = errors
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if errors == 0 or args.allow_errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
