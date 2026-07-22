#!/bin/bash
#SBATCH -J efinit_5390447
#SBATCH -p deimos
#SBATCH -N 1
#SBATCH -n 64
#SBATCH -o slurm-%j.out
#SBATCH -e slurm-%j.err
set -euo pipefail

WORK_DIR="__WORK_DIR__"
ABACUS_BIN="/path/to/remote-storage/sf_box/abacus-develop-pr-out-hsr-npz/build_ch3_npz/abacus_basic_para"

export OMP_NUM_THREADS=1
source /path/to/remote-home/sf_install/miniconda3/etc/profile.d/conda.sh
conda activate dftflow

export MODULESHOME=/usr/share/modules
export MODULEPATH=/APP/u22/x86/modulepath/Compilers:/APP/u22/x86/modulepath/application
export MODULES_CMD=/usr/lib/x86_64-linux-gnu/modulecmd.tcl
ml() { module ml "$@"; }
module() { _module_raw "$@" 2>&1; }
_module_raw() { eval `/usr/bin/tclsh8.6 /usr/lib/x86_64-linux-gnu/modulecmd.tcl bash "$@"`; }

for mod in intel/oneapi2023.2_noimpi mpi/mpich/4.1.2-icc-oneapi2023.2-ch3-shared hdf5/1.10.4-icc-oneapi2023.2-mpich-4.1.2-ch3; do
  module load "$mod"
done

export LD_LIBRARY_PATH=/path/to/remote-storage/sf_box/abacus-develop-pr-out-hsr-npz/build_ch3_npz/_deps/cnpy-build:/path/to/remote-home/sf_box/abacus-develop-LTSv3.10.1/elpa2024/lib:/path/to/remote-home/sf_box/abacus-develop-LTSv3.10.1/hdf5/lib:$LD_LIBRARY_PATH

cd "$WORK_DIR"
echo "[efinit] start $(date) work=$(pwd)"
echo "[efinit] init_chg/read_file_dir:"
grep -n "init_chg\\|read_file_dir\\|suffix" INPUT || true
ls -lh OUT.Scf-Spinoff/chg.cube || true

yhrun -N 1 -n 64 -p deimos "$ABACUS_BIN" > running.log 2>&1
rc=$?
echo "[efinit] abacus_rc=$rc end $(date)"

python /path/to/remote-storage/sf_box/abacusflow/abacus.py errors --work_dir . || true
python /path/to/remote-storage/sf_box/abacusflow/abacus.py converge --work_dir . || true
exit "$rc"
