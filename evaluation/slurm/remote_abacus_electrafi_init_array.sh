#!/bin/bash
#SBATCH -J efinit_array
#SBATCH -p debug
#SBATCH -N 1
#SBATCH -n 64
#SBATCH -o slurm-array-%A_%a.out
#SBATCH -e slurm-array-%A_%a.err
set -euo pipefail

TASK_LIST="${TASK_LIST:?TASK_LIST is required}"
PARTITION="${PARTITION:-debug}"
RUN_NODES="${RUN_NODES:?RUN_NODES is required}"
RUN_NTASKS="${RUN_NTASKS:?RUN_NTASKS is required}"
ABACUS_BIN="/path/to/remote-storage/sf_box/abacus-develop-pr-out-hsr-npz/build_ch3_npz/abacus_basic_para"

WORK_DIR=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$TASK_LIST")
if [[ -z "${WORK_DIR}" ]]; then
  echo "[efinit-array] empty task for index ${SLURM_ARRAY_TASK_ID}" >&2
  exit 2
fi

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
echo "[efinit-array] start $(date) task=${SLURM_ARRAY_TASK_ID} work=$(pwd) partition=${PARTITION} nodes=${RUN_NODES} ntasks=${RUN_NTASKS} omp=${OMP_NUM_THREADS}"
grep -n "suffix\\|init_chg\\|read_file_dir" INPUT || true
ls -lh OUT.Scf-Spinoff/chg.cube || true

set +e
yhrun -N "$RUN_NODES" -n "$RUN_NTASKS" -p "$PARTITION" "$ABACUS_BIN" > running.log 2>&1
rc=$?
set -e

if grep -q "#SCF IS CONVERGED#" OUT.Scf-ElectraFI-Init/running_scf.log 2>/dev/null; then
  echo "converged" > status_electrafi_init.txt
elif [[ "$rc" -eq 0 ]]; then
  echo "finished_not_converged" > status_electrafi_init.txt
else
  echo "failed_rc_${rc}" > status_electrafi_init.txt
fi

{
  echo "nodes=${RUN_NODES}"
  echo "ntasks=${RUN_NTASKS}"
  echo "omp=${OMP_NUM_THREADS}"
} > resource_electrafi_init.txt
echo "[efinit-array] rc=${rc} status=$(cat status_electrafi_init.txt) end $(date)"
exit "$rc"
