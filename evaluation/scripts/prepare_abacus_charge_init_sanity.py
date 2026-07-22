#!/usr/bin/env python3
"""Prepare ABACUS true-charge and charge-rescaled ElectraFI init sanity jobs."""

from __future__ import annotations

import argparse
import csv
import re
import shutil
from pathlib import Path


IDS = [
    "agm003157768",
    "agm001191620",
    "agm011674113",
    "agm015494310",
    "agm019981313",
    "agm005995705",
    "agm003241275",
    "agm003242572",
    "agm003248991",
    "agm002168669",
]


def parse_yhrun(script: Path) -> tuple[int, int, str]:
    for line in script.read_text(errors="replace").splitlines():
        if "yhrun" not in line or line.lstrip().startswith("#"):
            continue
        n_match = re.search(r"(?:^|\s)-n\s+(\d+)", line)
        nodes_match = re.search(r"(?:^|\s)-N\s+(\d+)", line)
        if n_match and nodes_match:
            return int(nodes_match.group(1)), int(n_match.group(1)), line.strip()
    raise ValueError(f"No yhrun -N/-n line found in {script}")


def patch_input(src: Path, dst: Path) -> None:
    lines = src.read_text().splitlines()
    out: list[str] = []
    seen_init = False
    seen_read = False
    for line in lines:
        parts = line.split()
        key = parts[0] if parts else ""
        if key == "init_chg":
            out.append("init_chg            file")
            seen_init = True
        elif key == "read_file_dir":
            out.append("read_file_dir       ./OUT.Scf-Spinoff")
            seen_read = True
        else:
            out.append(line)
    if not seen_init:
        out.append("init_chg            file")
    if not seen_read:
        out.append("read_file_dir       ./OUT.Scf-Spinoff")
    dst.write_text("\n".join(out) + "\n")


def read_cube(path: Path) -> tuple[list[str], list[str], list[float], float, float]:
    lines = path.read_text(errors="replace").splitlines()
    if len(lines) < 6:
        raise ValueError(f"Cube too short: {path}")
    natoms = int(lines[2].split()[0])
    grid_lines = lines[3:6]
    ngrid = 1
    volume_bohr3 = 1.0
    vectors = []
    for line in grid_lines:
        parts = line.split()
        n = int(parts[0])
        vec = [float(x) for x in parts[1:4]]
        ngrid *= n
        vectors.append(vec)
    # Triple product of full cell vectors. Cube stores voxel vectors.
    a = [vectors[0][i] * int(grid_lines[0].split()[0]) for i in range(3)]
    b = [vectors[1][i] * int(grid_lines[1].split()[0]) for i in range(3)]
    c = [vectors[2][i] * int(grid_lines[2].split()[0]) for i in range(3)]
    volume_bohr3 = abs(
        a[0] * (b[1] * c[2] - b[2] * c[1])
        - a[1] * (b[0] * c[2] - b[2] * c[0])
        + a[2] * (b[0] * c[1] - b[1] * c[0])
    )
    data_start = 6 + natoms
    header = lines[:data_start]
    raw = [float(x) for line in lines[data_start:] for x in line.split()]
    if len(raw) != ngrid:
        raise ValueError(f"{path}: expected {ngrid} cube values, found {len(raw)}")
    integral = sum(raw) * volume_bohr3 / ngrid
    return header, lines[data_start:], raw, integral, volume_bohr3


def write_cube_scaled(src: Path, dst: Path, scale: float) -> None:
    header, _, raw, _, _ = read_cube(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w") as handle:
        for line in header:
            handle.write(line + "\n")
        for start in range(0, len(raw), 6):
            handle.write(" ".join(f"{value * scale:.6e}" for value in raw[start:start + 6]))
            handle.write("\n")


def make_run_script(dst: Path, sample: str, nodes: int, nproc: int) -> None:
    script = dst / f"{sample}_single.sh"
    script.write_text(
        f"""#!/bin/bash
export OMP_NUM_THREADS=1

source /path/to/remote-home/sf_install/miniconda3/etc/profile.d/conda.sh
conda activate dftflow

export MODULESHOME=/usr/share/modules
export MODULEPATH=/APP/u22/x86/modulepath/Compilers:/APP/u22/x86/modulepath/application
export MODULES_CMD=/usr/lib/x86_64-linux-gnu/modulecmd.tcl
ml() {{ module ml "$@"; }}
module() {{ _module_raw "$@" 2>&1; }}
_module_raw() {{ eval `/usr/bin/tclsh8.6 /usr/lib/x86_64-linux-gnu/modulecmd.tcl bash "$@"`; }}

for mod in intel/oneapi2023.2_noimpi mpi/mpich/4.1.2-icc-oneapi2023.2-ch3-shared hdf5/1.10.4-icc-oneapi2023.2-mpich-4.1.2-ch3; do
  module load $mod
done

export LD_LIBRARY_PATH=/path/to/remote-storage/sf_box/abacus-develop-pr-out-hsr-npz/build_ch3_npz/_deps/cnpy-build:/path/to/remote-home/sf_box/abacus-develop-LTSv3.10.1/elpa2024/lib:/path/to/remote-home/sf_box/abacus-develop-LTSv3.10.1/hdf5/lib:$LD_LIBRARY_PATH

cd "{dst}" || exit 1
rm -rf OUT.Scf-Spinoff-H output_HR0.npz output_SR.npz output_DM0.npz running.log status.txt error.txt converge.txt
echo "[sanity] $(pwd)"
grep -n "suffix\\|init_chg\\|read_file_dir\\|scf_thr\\|scf_nmax" INPUT || true
ls -lh OUT.Scf-Spinoff/chg.cube || exit 2
yhrun -N {nodes} -n {nproc} -p deimos /path/to/remote-storage/sf_box/abacus-develop-pr-out-hsr-npz/build_ch3_npz/abacus_basic_para > running.log 2>&1
python "/path/to/remote-storage/sf_box/abacusflow/abacus.py" errors --work_dir "."
python "/path/to/remote-storage/sf_box/abacusflow/abacus.py" converge --work_dir "."
"""
    )
    script.chmod(0o755)


def prepare_case(src_dir: Path, dst_dir: Path, sample: str, cube_src: Path, nodes: int, nproc: int) -> None:
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    (dst_dir / "OUT.Scf-Spinoff").mkdir(parents=True)
    for name in ["STRU", "KPT", "structure.mcif"]:
        shutil.copy2(src_dir / name, dst_dir / name)
    patch_input(src_dir / "INPUT", dst_dir / "INPUT")
    shutil.copy2(cube_src, dst_dir / "OUT.Scf-Spinoff" / "chg.cube")
    make_run_script(dst_dir, sample, nodes, nproc)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cold-root", required=True, type=Path)
    parser.add_argument("--electrafi-cube-root", required=True, type=Path)
    parser.add_argument("--true-work-root", required=True, type=Path)
    parser.add_argument("--rescaled-work-root", required=True, type=Path)
    args = parser.parse_args()

    args.true_work_root.mkdir(parents=True, exist_ok=True)
    args.rescaled_work_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for sample in IDS:
        src_dir = args.cold_root / sample
        script = next(src_dir.glob("*.sh"))
        nodes, nproc, yhrun = parse_yhrun(script)
        true_cube = src_dir / "OUT.Scf-Spinoff-H" / "chg.cube"
        pred_cube = args.electrafi_cube_root / sample / "chg.cube"
        _, _, _, true_integral, _ = read_cube(true_cube)
        _, _, _, pred_integral, _ = read_cube(pred_cube)
        scale = true_integral / pred_integral

        true_dst = args.true_work_root / sample
        rescaled_dst = args.rescaled_work_root / sample
        prepare_case(src_dir, true_dst, sample, true_cube, nodes, nproc)
        if rescaled_dst.exists():
            shutil.rmtree(rescaled_dst)
        (rescaled_dst / "OUT.Scf-Spinoff").mkdir(parents=True)
        for name in ["STRU", "KPT", "structure.mcif"]:
            shutil.copy2(src_dir / name, rescaled_dst / name)
        patch_input(src_dir / "INPUT", rescaled_dst / "INPUT")
        write_cube_scaled(pred_cube, rescaled_dst / "OUT.Scf-Spinoff" / "chg.cube", scale)
        make_run_script(rescaled_dst, sample, nodes, nproc)
        rows.append(
            {
                "sample": sample,
                "nproc": nproc,
                "nodes": nodes,
                "true_integral": true_integral,
                "pred_integral": pred_integral,
                "scale": scale,
                "source_yhrun": yhrun,
                "true_work_dir": str(true_dst),
                "rescaled_work_dir": str(rescaled_dst),
            }
        )

    for root in [args.true_work_root, args.rescaled_work_root]:
        with (root / "task_dirs.txt").open("w") as handle:
            for sample in IDS:
                handle.write(str(root / sample) + "\n")
    with (args.rescaled_work_root / "charge_rescale_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"prepared true={args.true_work_root}")
    print(f"prepared rescaled={args.rescaled_work_root}")


if __name__ == "__main__":
    main()
